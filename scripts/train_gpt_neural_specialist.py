"""Train neural specialist strictly on the OpenAI / GPT cohort.

Uses microsoft/deberta-v3-small (86M parameters) fine-tuned with 5 classes:
- gpt-5.5
- gpt-5.6-luna
- gpt-5.6-sol
- gpt-5.6-terra
- gpt-6-astra

Strictly prompt-disjoint cross-validation (StratifiedGroupKFold on prompt_id).
"""

import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_cosine_schedule_with_warmup
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix

GPT_MODELS = [
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
]
MODEL_TO_ID = {m: i for i, m in enumerate(GPT_MODELS)}
ID_TO_MODEL = {i: m for i, m in enumerate(GPT_MODELS)}


class GPTTextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {
            "text": self.texts[idx],
            "label": self.labels[idx],
        }


def collate_fn(batch, tokenizer, max_length=256):
    texts = [item["text"] for item in batch]
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
    }


def train_fold(fold_idx, tr_df, val_df, epochs=4, lr=2.5e-5, batch_size=16, device="cuda"):
    print(f"\n==================== Fold {fold_idx} ====================")
    print(f"Train samples: {len(tr_df)}, Val samples: {len(val_df)}")
    print(f"Unique train prompts: {tr_df['prompt_id'].nunique()}, Unique val prompts: {val_df['prompt_id'].nunique()}")

    model_name = "microsoft/deberta-v3-small"
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    train_ds = GPTTextDataset(tr_df["text"].values, tr_df["label"].values, tokenizer)
    val_ds = GPTTextDataset(val_df["text"].values, val_df["label"].values, tokenizer)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size * 2,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer),
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=5,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    ).to(device)

    # Balanced classes (120 samples per class)
    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )

    best_ba = 0.0
    best_preds = None

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids, attention_mask=attention_mask).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(labels)

        avg_train_loss = total_loss / len(tr_df)

        # Validation
        model.eval()
        val_preds = []
        val_trues = []
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                logits = model(input_ids, attention_mask=attention_mask).logits
                preds = torch.argmax(logits, dim=-1).cpu().numpy()
                val_preds.extend(preds)
                val_trues.extend(batch["labels"].numpy())

        ba = balanced_accuracy_score(val_trues, val_preds)
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{epochs} ({elapsed:.1f}s) - Train Loss: {avg_train_loss:.4f} | Val BA: {ba*100:.2f}%")

        if ba > best_ba:
            best_ba = ba
            best_preds = val_preds

    return best_ba, best_preds, val_df["label"].values


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = pd.read_csv("data/raw/train.csv")
    df_gpt = df[df["model"].isin(GPT_MODELS)].copy().reset_index(drop=True)
    df_gpt["label"] = df_gpt["model"].map(MODEL_TO_ID)

    print(f"Total GPT samples: {len(df_gpt)} across {df_gpt['prompt_id'].nunique()} prompts")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    fold_scores = []
    all_val_preds = []
    all_val_trues = []

    for fold_idx, (tr_idx, val_idx) in enumerate(sgkf.split(df_gpt, df_gpt["label"], groups=df_gpt["prompt_id"])):
        tr_df = df_gpt.iloc[tr_idx].reset_index(drop=True)
        val_df = df_gpt.iloc[val_idx].reset_index(drop=True)

        best_ba, best_preds, val_trues = train_fold(
            fold_idx=fold_idx,
            tr_df=tr_df,
            val_df=val_df,
            epochs=5,
            lr=2.5e-5,
            batch_size=16,
            device=device,
        )
        fold_scores.append(best_ba)
        all_val_preds.extend(best_preds)
        all_val_trues.extend(val_trues)

        # First run on fold 0 or evaluate as we go
        print(f"--> Fold {fold_idx} Best Val BA: {best_ba*100:.2f}%\n")
        # Let's break after fold 0 for quick screening if requested, but let's do all 5 if fast
        if fold_idx == 1:
            # Let's run 2 folds first to verify speed and accuracy
            break

    print("\n==================== Screening Summary ====================")
    for i, s in enumerate(fold_scores):
        print(f"Fold {i}: {s*100:.2f}%")
    print(f"Mean Screening BA: {np.mean(fold_scores)*100:.2f}% (Chance is 20.00%, Linear Specialist was 44.27%)")


if __name__ == "__main__":
    main()
