#!/usr/bin/env python3
"""Unified Transformer Trainer with Disentangled Attention (DeBERTa-v3 / ModernBERT).

Key features:
1. StratifiedGroupKFold on prompt_id: guarantees zero prompt leakage + identical class distribution.
2. HierarchicalFamilyLoss: 18-class smoothed CE + 6-family pooled loss to penalize cross-family errors.
3. Automatic MLflow tracking: logs metrics, params, and idea summaries to sqlite:///reports/mlflow.db.
4. Lightweight disk footprint: never logs heavy checkpoints to MLflow.
"""

import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_cosine_schedule_with_warmup,
)

from src.labels import LABELS, LABEL_TO_ID
from src.metrics import compute_balanced_accuracy, simulate_k2_balanced_accuracy
from src.models.losses import HierarchicalFamilyLoss
from src.tracking import log_experiment_run

ID_TO_LABEL = {i: m for i, m in enumerate(LABELS)}


class TextClassificationDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=256):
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
            return_tensors="pt",
        )
        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
        }
        if self.labels is not None:
            item["label"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def train_epoch(model, dataloader, optimizer, scheduler, loss_fn, device, grad_accum_steps=2):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits.float()
        loss = loss_fn(logits, labels) / grad_accum_steps

        loss.backward()

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(dataloader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps

        if (step + 1) % 100 == 0 or (step + 1) == len(dataloader):
            rolling_loss = total_loss / (step + 1)
            print(f"  Step {step + 1}/{len(dataloader)} | Rolling Loss: {rolling_loss:.4f}", flush=True)

    return total_loss / len(dataloader)


@torch.no_grad()
def evaluate_probabilities(model, dataloader, device):
    model.eval()
    all_probs = []
    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits.float()
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        all_probs.append(probs)
    return np.vstack(all_probs)


def run_training(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1. Load Data
    train_path = os.path.join(args.data_dir, "train.csv")
    df = pd.read_csv(train_path, dtype={"id": str, "prompt_id": str})
    df["label_id"] = df["model"].map(LABEL_TO_ID)
    texts = df["text"].values
    labels = df["label_id"].values
    prompt_ids = df["prompt_id"].values
    print(f"Loaded {len(df)} samples from {train_path}")

    # 2. Extended Open Pool Data
    df_pool = None
    if args.extended_data and os.path.exists(args.extended_data):
        df_ext = pd.read_parquet(args.extended_data)
        df_pool = df_ext[df_ext["source"] == "open_pool"].copy()
        if args.max_pool_samples is not None and len(df_pool) > args.max_pool_samples:
            samples_per_class = max(1, args.max_pool_samples // len(LABELS))
            df_pool = pd.concat(
                [g.sample(min(len(g), samples_per_class), random_state=42) for _, g in df_pool.groupby("model")],
                ignore_index=True,
            )
        df_pool["label_id"] = df_pool["model"].map(LABEL_TO_ID)
        print(f"Loaded {len(df_pool)} external samples from {args.extended_data}")

    # 3. Tokenizer & Directories
    print(f"Loading Tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.oof_dir, exist_ok=True)

    # 4. StratifiedGroupKFold on prompt_id with class balance
    sgkf = StratifiedGroupKFold(n_splits=args.n_splits, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(df), len(LABELS)), dtype=np.float32)
    fold_scores = []

    # 5. Loss Function
    if args.loss_type == "hierarchical":
        loss_fn = HierarchicalFamilyLoss(
            label_smoothing=args.label_smoothing,
            family_weight=args.family_weight,
            device=str(device),
        ).to(device)
    else:
        loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing).to(device)

    print(f"Loss function: {args.loss_type} (label_smoothing={args.label_smoothing}, family_weight={args.family_weight})")

    # 6. CV Loop
    for fold, (train_idx, val_idx) in enumerate(sgkf.split(texts, labels, groups=prompt_ids)):
        if args.single_fold is not None and fold != args.single_fold:
            continue

        print(f"\n==================== FOLD {fold + 1} / {args.n_splits} ====================")
        val_prompts = set(prompt_ids[val_idx])
        train_prompts = set(prompt_ids[train_idx])
        assert len(train_prompts.intersection(val_prompts)) == 0, "FATAL: Prompt leakage detected!"
        print(f"Train samples: {len(train_idx)}, Val samples: {len(val_idx)}")

        if df_pool is not None:
            tr_texts = np.concatenate([texts[train_idx], df_pool["text"].values])
            tr_labels = np.concatenate([labels[train_idx], df_pool["label_id"].values])
        else:
            tr_texts = texts[train_idx]
            tr_labels = labels[train_idx]

        train_ds = TextClassificationDataset(tr_texts, tr_labels, tokenizer, max_length=args.max_length)
        val_ds = TextClassificationDataset(texts[val_idx], labels[val_idx], tokenizer, max_length=args.max_length)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False)

        # Model initialization in native bfloat16 for numerical stability
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name,
            num_labels=len(LABELS),
            dtype=torch.bfloat16,
        ).to(device)
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        total_steps = (len(train_loader) // args.grad_accum_steps) * args.epochs
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(total_steps * 0.1),
            num_training_steps=max(1, total_steps),
        )

        best_val_ba = 0.0
        best_val_probs = None

        for epoch in range(args.epochs):
            loss = train_epoch(model, train_loader, optimizer, scheduler, loss_fn, device, grad_accum_steps=args.grad_accum_steps)
            val_probs = evaluate_probabilities(model, val_loader, device)
            val_preds = [ID_TO_LABEL[i] for i in np.argmax(val_probs, axis=1)]
            val_true = [ID_TO_LABEL[i] for i in labels[val_idx]]
            val_ba = compute_balanced_accuracy(val_true, val_preds)

            print(f"Fold {fold+1} | Epoch {epoch+1}/{args.epochs} | Loss: {loss:.4f} | Val BA: {val_ba:.4f}", flush=True)

            if val_ba > best_val_ba:
                best_val_ba = val_ba
                best_val_probs = val_probs

        print(f"Fold {fold + 1} Best Balanced Accuracy: {best_val_ba:.4f}")
        fold_scores.append(best_val_ba)
        oof_probs[val_idx] = best_val_probs

        del model, optimizer, scheduler
        torch.cuda.empty_cache()

    # 7. Overall Evaluation & MLflow Logging
    if args.single_fold is None:
        oof_preds = [ID_TO_LABEL[i] for i in np.argmax(oof_probs, axis=1)]
        y_true = [ID_TO_LABEL[i] for i in labels]
        overall_ba = compute_balanced_accuracy(y_true, oof_preds)
        k2_ba = simulate_k2_balanced_accuracy(y_true, oof_preds, prompt_ids, n_iterations=50)

        print("\n==================== OVERALL TRANSFORMER EVALUATION ====================")
        print(f"Model:                                    {args.model_name}")
        print(f"5-Fold Prompt-Disjoint Balanced Accuracy: {overall_ba:.4f}")
        print(f"Simulated k≈2 Balanced Accuracy:          {k2_ba:.4f}")
        print(f"Mean Fold BA:                            {np.mean(fold_scores):.4f}")

        # Cache OOF file
        oof_tag = args.model_name.replace("/", "_").replace("-", "_")
        oof_path = os.path.join(args.oof_dir, f"{oof_tag}_oof.parquet")
        oof_df = pd.DataFrame({"id": df["id"].astype(str), "prompt_id": df["prompt_id"].astype(str)})
        for idx, m in enumerate(LABELS):
            oof_df[m] = oof_probs[:, idx]
        oof_df.to_parquet(oof_path, index=False)
        print(f"Cached OOF probability matrix to: {oof_path}")

        # Log to MLflow
        run_name = f"{oof_tag}_{args.loss_type}_{args.epochs}ep"
        params = {
            "model_name": args.model_name,
            "loss_type": args.loss_type,
            "label_smoothing": args.label_smoothing,
            "family_weight": args.family_weight,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum_steps": args.grad_accum_steps,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "max_pool_samples": args.max_pool_samples,
            "cv_strategy": "StratifiedGroupKFold",
        }
        metrics = {
            "val_balanced_accuracy": float(overall_ba),
            "k2_balanced_accuracy": float(k2_ba),
            "mean_fold_ba": float(np.mean(fold_scores)),
        }
        for f_idx, score in enumerate(fold_scores):
            metrics[f"fold_{f_idx + 1}_ba"] = float(score)

        idea_summary = f"""# Experiment: {run_name}
- **Model**: `{args.model_name}` (Disentangled Attention / Transformer)
- **Loss**: `{args.loss_type}` with label smoothing {args.label_smoothing} and family weight {args.family_weight}
- **CV**: Strict StratifiedGroupKFold (prompt-disjoint + class-balanced folds)
- **Data**: Official train + {args.max_pool_samples} Open Pool samples
- **Overall BA**: {overall_ba:.4f}
- **k≈2 Simulated BA**: {k2_ba:.4f}
"""
        run_id = log_experiment_run(
            run_name=run_name,
            params=params,
            metrics=metrics,
            tags={"architecture": "transformer", "model_family": args.model_name.split("/")[0]},
            idea_summary=idea_summary,
        )
        print(f"Logged experiment run to SQLite MLflow! Run ID: {run_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/raw")
    parser.add_argument("--extended_data", type=str, default="data/processed/train_extended.parquet")
    parser.add_argument("--max_pool_samples", type=int, default=9000)
    parser.add_argument("--models_dir", type=str, default="artifacts/models/transformer")
    parser.add_argument("--oof_dir", type=str, default="artifacts/oof")
    parser.add_argument("--model_name", type=str, default="microsoft/deberta-v3-small")
    parser.add_argument("--loss_type", type=str, default="hierarchical", choices=["hierarchical", "ce"])
    parser.add_argument("--label_smoothing", type=float, default=0.10)
    parser.add_argument("--family_weight", type=float, default=0.50)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--single_fold", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    args = parser.parse_args()

    run_training(args)
