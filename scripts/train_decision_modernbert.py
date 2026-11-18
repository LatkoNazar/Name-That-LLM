#!/usr/bin/env python3
"""
train_decision_modernbert.py — Train ModernBERT-base 18-class Decision Model
with strict 5-Fold Prompt-Disjoint CV (GroupKFold on prompt_id).
Saves model checkpoints to artifacts/models/decision_modernbert/
and caches OOF probability matrix to artifacts/oof/modernbert_oof.parquet.
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import GroupKFold
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_cosine_schedule_with_warmup,
)
from src.metrics import compute_balanced_accuracy, simulate_k2_balanced_accuracy

# 18 target model classes
TARGET_MODELS = [
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "glm-5.3", "glm-5.3-flash",
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "kimi-k3", "qwen3.8-max"
]
LABEL_TO_ID = {m: i for i, m in enumerate(TARGET_MODELS)}
ID_TO_LABEL = {i: m for i, m in enumerate(TARGET_MODELS)}


class TextDecisionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = list(texts)
        self.labels = list(labels) if labels is not None else None
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }
        if self.labels is not None:
            item["label"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train_epoch(model, dataloader, optimizer, scheduler, device, grad_accum_steps=4):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()
    for step, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss / grad_accum_steps

        loss.backward()

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(dataloader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if (step + 1) % 400 == 0:
            current_loss = total_loss / (step + 1)
            print(f"  Step {step + 1}/{len(dataloader)} | Rolling Loss: {current_loss:.4f}", flush=True)

        total_loss += loss.item() * grad_accum_steps
    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate_probabilities(model, dataloader, device):
    model.eval()
    all_probs = []
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
    return np.vstack(all_probs)


def run_training(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Load data
    train_path = os.path.join(args.data_dir, "train.csv")
    df = pd.read_csv(train_path, dtype={"id": str, "prompt_id": str})
    print(f"Loaded {len(df)} samples from {train_path}")

    # Prepare labels
    df["label_id"] = df["model"].map(LABEL_TO_ID)
    texts = df["text"].values
    labels = df["label_id"].values
    prompt_ids = df["prompt_id"].values

    # Load extended data if available
    df_pool = None
    if args.extended_data and os.path.exists(args.extended_data):
        df_ext = pd.read_parquet(args.extended_data)
        # Filter to only open_pool samples so we don't duplicate official train
        df_pool = df_ext[df_ext["source"] == "open_pool"].copy()
        if args.max_pool_samples is not None and len(df_pool) > args.max_pool_samples:
            samples_per_class = max(1, args.max_pool_samples // len(TARGET_MODELS))
            df_pool = pd.concat(
                [g.sample(min(len(g), samples_per_class), random_state=42) for _, g in df_pool.groupby("model")],
                ignore_index=True
            )
        df_pool["label_id"] = df_pool["model"].map(LABEL_TO_ID)
        print(f"Loaded {len(df_pool)} external samples from {args.extended_data}")

    # Initialize tokenizer
    model_name = args.model_name
    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Output directories
    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.oof_dir, exist_ok=True)

    # 5-Fold Prompt-Disjoint CV
    gkf = GroupKFold(n_splits=args.n_splits)
    oof_probs = np.zeros((len(df), len(TARGET_MODELS)), dtype=np.float32)

    fold_scores = []
    for fold, (train_idx, val_idx) in enumerate(gkf.split(texts, labels, groups=prompt_ids)):
        if args.single_fold is not None and fold != args.single_fold:
            continue

        print(f"\n==================== FOLD {fold + 1} / {args.n_splits} ====================")
        print(f"Train samples: {len(train_idx)}, Val samples: {len(val_idx)}")
        # Check prompt leak
        train_prompts = set(prompt_ids[train_idx])
        val_prompts = set(prompt_ids[val_idx])
        assert len(train_prompts.intersection(val_prompts)) == 0, "FATAL: Prompt leakage detected!"

        # Datasets & Loaders
        if df_pool is not None:
            train_texts = np.concatenate([texts[train_idx], df_pool["text"].values])
            train_labels = np.concatenate([labels[train_idx], df_pool["label_id"].values])
            print(f"Total training samples with Open Pool: {len(train_texts)} (Train: {len(train_idx)} official + {len(df_pool)} pool)")
        else:
            train_texts = texts[train_idx]
            train_labels = labels[train_idx]

        train_ds = TextDecisionDataset(train_texts, train_labels, tokenizer, max_length=args.max_length)
        val_ds = TextDecisionDataset(texts[val_idx], labels[val_idx], tokenizer, max_length=args.max_length)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False)

        # Model initialization in bfloat16 with activation checkpointing (<1 GB VRAM)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(TARGET_MODELS),
            dtype=torch.bfloat16
        ).to(device)
        model.gradient_checkpointing_enable()

        # Optimizer & Scheduler
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        total_steps = (len(train_loader) // args.grad_accum_steps) * args.epochs
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * 0.1),
            num_training_steps=max(1, total_steps)
        )

        # Training loop
        best_val_ba = 0.0
        best_val_probs = None
        for epoch in range(args.epochs):
            loss = train_epoch(model, train_loader, optimizer, scheduler, device, grad_accum_steps=args.grad_accum_steps)
            val_probs = evaluate_probabilities(model, val_loader, device)
            val_preds = [ID_TO_LABEL[i] for i in np.argmax(val_probs, axis=1)]
            val_true = [ID_TO_LABEL[i] for i in labels[val_idx]]
            val_ba = compute_balanced_accuracy(val_true, val_preds)

            print(f"Fold {fold+1} | Epoch {epoch+1}/{args.epochs} | Loss: {loss:.4f} | Val BA: {val_ba:.4f}")
            if val_ba > best_val_ba:
                best_val_ba = val_ba
                best_val_probs = val_probs
                # Save best fold model
                fold_dir = os.path.join(args.models_dir, f"fold_{fold}")
                model.save_pretrained(fold_dir)
                tokenizer.save_pretrained(fold_dir)

        print(f"Fold {fold + 1} Best Balanced Accuracy: {best_val_ba:.4f}")
        fold_scores.append(best_val_ba)
        oof_probs[val_idx] = best_val_probs

        # Free GPU memory
        del model, optimizer, scheduler
        torch.cuda.empty_cache()

    # Overall OOF Evaluation
    if args.single_fold is None:
        oof_preds = [ID_TO_LABEL[i] for i in np.argmax(oof_probs, axis=1)]
        y_true = [ID_TO_LABEL[i] for i in labels]
        overall_ba = compute_balanced_accuracy(y_true, oof_preds)
        k2_ba = simulate_k2_balanced_accuracy(y_true, oof_preds, prompt_ids, n_iterations=50)

        print("\n==================== OVERALL MODERNBERT OOF ====================")
        print(f"5-Fold Prompt-Disjoint Balanced Accuracy: {overall_ba:.4f}")
        print(f"Simulated k~2 Balanced Accuracy:          {k2_ba:.4f}")
        print(f"Mean Fold BA:                            {np.mean(fold_scores):.4f}")

        # Cache OOF parquet
        oof_df = pd.DataFrame({"id": df["id"].astype(str), "prompt_id": df["prompt_id"].astype(str)})
        for idx, m in enumerate(TARGET_MODELS):
            oof_df[m] = oof_probs[:, idx]
        oof_out = os.path.join(args.oof_dir, "modernbert_oof.parquet")
        oof_df.to_parquet(oof_out, index=False)
        print(f"Cached OOF probability matrix to: {oof_out}")

        # Save metric report
        report = {
            "model_name": model_name,
            "overall_ba": float(overall_ba),
            "k2_ba": float(k2_ba),
            "fold_scores": [float(s) for s in fold_scores],
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size
        }
        report_path = os.path.join("reports", "modernbert_study.json")
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"Saved report to: {report_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/raw")
    parser.add_argument("--extended_data", type=str, default="data/processed/train_extended.parquet")
    parser.add_argument("--max_pool_samples", type=int, default=None, help="Max open pool samples to use (evenly sampled across 18 classes)")
    parser.add_argument("--models_dir", type=str, default="artifacts/models/decision_modernbert")
    parser.add_argument("--oof_dir", type=str, default="artifacts/oof")
    parser.add_argument("--model_name", type=str, default="answerdotai/ModernBERT-base")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--single_fold", type=int, default=None, help="Train only a single fold for fast benchmark (0..4)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    args = parser.parse_args()
    run_training(args)
