#!/usr/bin/env python3
"""Evaluate Train and Validation Scores for Individual Models and Combined Ensemble on Fold 0.

Wired components:
1. Calibrated Ridge Classifier (Multi-view TF-IDF + Stylometry)
2. Calibrated Logistic Classifier (Multi-view TF-IDF + Stylometry)
3. Provider Specialists (Claude, GPT, Gemini, GLM)
4. DeBERTa-v3-small (Hierarchical Loss + Disentangled Attention)
5. LogSumExp Invariant Fused Ensemble
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.labels import LABELS, LABEL_TO_ID, ID_TO_LABEL, FAMILY_MEMBERS
from src.metrics import compute_balanced_accuracy, simulate_k2_balanced_accuracy
from src.features.tfidf import MultiViewTfidfExtractor
from src.models.baselines import CalibratedRidgeClassifier, CalibratedLogisticClassifier
from src.models.specialists import ClaudeSpecialist, GPTSpecialist, GeminiSpecialist, GLMSpecialist
from src.models.ensemble.combiner import LogSumExpCombiner
from src.models.transformer.dataset import PreTokenizedDataset, create_dynamic_collator
from torch.utils.data import DataLoader


def evaluate_transformer(
    model_path: str,
    tokenizer_name: str,
    train_texts: list,
    val_texts: list,
    device: torch.device,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load trained DeBERTa checkpoint and compute train and val probabilities."""
    print(f"\n--- Running DeBERTa-v3-small Inference ---")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    collator = create_dynamic_collator(pad_token_id=tokenizer.pad_token_id, max_length=256)

    # Pre-tokenize
    tr_enc = tokenizer(train_texts, truncation=True, max_length=256)
    val_enc = tokenizer(val_texts, truncation=True, max_length=256)

    tr_loader = DataLoader(
        PreTokenizedDataset(tr_enc["input_ids"], tr_enc["attention_mask"]),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        PreTokenizedDataset(val_enc["input_ids"], val_enc["attention_mask"]),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        tokenizer_name,
        num_labels=len(LABELS),
        dtype=torch.bfloat16,
    ).to(device)

    # Load weights
    print(f"Loading weights from: {model_path}")
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    def predict(loader):
        probs_list = []
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(device, non_blocking=True)
                mask = batch["attention_mask"].to(device, non_blocking=True)
                out = model(input_ids=ids, attention_mask=mask)
                probs = torch.softmax(out.logits.float(), dim=-1).cpu().numpy()
                probs_list.append(probs)
        return np.vstack(probs_list)

    t0 = time.time()
    val_probs = predict(val_loader)
    print(f"  Val inference done ({len(val_texts)} samples) in {time.time() - t0:.2f}s")
    t0 = time.time()
    tr_probs = predict(tr_loader)
    print(f"  Train inference done ({len(train_texts)} samples) in {time.time() - t0:.2f}s")

    del model
    torch.cuda.empty_cache()
    return tr_probs, val_probs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"==================================================================")
    print(f"  FOLD 0 COMPREHENSIVE TRAIN & VAL EVALUATION + ENSEMBLE FUSION")
    print(f"  Device: {device}")
    print(f"==================================================================")

    # 1. Load Data
    train_path = "data/raw/train.csv"
    df = pd.read_csv(train_path, dtype={"id": str, "prompt_id": str})
    df["label_id"] = df["model"].map(LABEL_TO_ID)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(df, df["label_id"], groups=df["prompt_id"]))
    train_idx, val_idx = splits[0]

    tr_df = df.iloc[train_idx].copy().reset_index(drop=True)
    val_df = df.iloc[val_idx].copy().reset_index(drop=True)

    y_train = tr_df["label_id"].values
    y_val = val_df["label_id"].values
    y_train_str = tr_df["model"].values
    y_val_str = val_df["model"].values
    val_groups = val_df["prompt_id"].values

    print(f"\nFold 0 Dataset:")
    print(f"  Train: {len(tr_df)} samples across {tr_df['prompt_id'].nunique()} prompts")
    print(f"  Val:   {len(val_df)} samples across {val_df['prompt_id'].nunique()} prompts (zero leakage)")

    # 2. Extract Multi-View TF-IDF Features
    print(f"\n--- Extracting Multi-View TF-IDF + Stylometry ---")
    t0 = time.time()
    fe = MultiViewTfidfExtractor()
    X_train = fe.fit_transform(tr_df["text"].values)
    X_val = fe.transform(val_df["text"].values)
    print(f"Feature matrix shape: {X_train.shape} in {time.time() - t0:.2f}s")

    # 3. Train Base Linear Models
    print(f"\n--- Training Calibrated Ridge & Logistic ---")
    clf_ridge = CalibratedRidgeClassifier(alpha=1.0)
    clf_ridge.fit(X_train, y_train_str)
    ridge_tr_probs = clf_ridge.predict_proba(X_train)
    ridge_val_probs = clf_ridge.predict_proba(X_val)

    clf_lr = CalibratedLogisticClassifier(C=2.0)
    clf_lr.fit(X_train, y_train_str)
    lr_tr_probs = clf_lr.predict_proba(X_train)
    lr_val_probs = clf_lr.predict_proba(X_val)

    # 4. Train Provider Specialists
    print(f"\n--- Training Provider Specialists (Claude, GPT, Gemini, GLM) ---")
    spec_classes = {
        "claude": ClaudeSpecialist,
        "gpt": GPTSpecialist,
        "gemini": GeminiSpecialist,
        "glm": GLMSpecialist,
    }
    specialists = {}
    spec_tr_probs = {}
    spec_val_probs = {}

    for name, cls in spec_classes.items():
        spec = cls()
        target_models = spec.target_models
        lab_mask = np.isin(y_train_str, target_models)
        spec.fit(
            X=tr_df["text"].values[lab_mask],
            y=y_train_str[lab_mask],
            prompt_ids=tr_df["prompt_id"].values[lab_mask],
        )
        specialists[name] = spec
        spec_tr_probs[name] = spec.predict_proba(tr_df["text"].values)
        spec_val_probs[name] = spec.predict_proba(val_df["text"].values)

    # 5. Evaluate Trained DeBERTa-v3 Checkpoint
    deberta_weights = "artifacts/models/transformer/microsoft_deberta_v3_small_fold_0.pt"
    if os.path.exists(deberta_weights):
        deb_tr_probs, deb_val_probs = evaluate_transformer(
            model_path=deberta_weights,
            tokenizer_name="microsoft/deberta-v3-small",
            train_texts=list(tr_df["text"].values),
            val_texts=list(val_df["text"].values),
            device=device,
        )
    else:
        print(f"Warning: DeBERTa checkpoint not found at {deberta_weights}")
        deb_tr_probs = np.ones((len(tr_df), len(LABELS))) / len(LABELS)
        deb_val_probs = np.ones((len(val_df), len(LABELS))) / len(LABELS)

    # 6. Evaluate Individual Models
    def eval_probs(tr_p, val_p):
        tr_pred = [ID_TO_LABEL[i] for i in np.argmax(tr_p, axis=1)]
        val_pred = [ID_TO_LABEL[i] for i in np.argmax(val_p, axis=1)]
        tr_ba = compute_balanced_accuracy(y_train_str, tr_pred)
        val_ba = compute_balanced_accuracy(y_val_str, val_pred)
        k2_ba = simulate_k2_balanced_accuracy(y_val_str, val_pred, val_groups, n_iterations=50)
        return tr_ba, val_ba, k2_ba

    models_eval = {}
    models_eval["Ridge Classifier"] = eval_probs(ridge_tr_probs, ridge_val_probs)
    models_eval["Logistic Regression"] = eval_probs(lr_tr_probs, lr_val_probs)
    models_eval["DeBERTa-v3-small (Hierarchical)"] = eval_probs(deb_tr_probs, deb_val_probs)

    # Linear Base Blend (Ridge + Logistic + DeBERTa)
    # Using balanced weights: Logistic 0.55, DeBERTa 0.30, Ridge 0.15
    w_lr, w_deb, w_ridge = 0.55, 0.30, 0.15
    base_tr_probs = w_lr * lr_tr_probs + w_deb * deb_tr_probs + w_ridge * ridge_tr_probs
    base_val_probs = w_lr * lr_val_probs + w_deb * deb_val_probs + w_ridge * ridge_val_probs
    models_eval["Base Blend (LR+Deb+Ridge)"] = eval_probs(base_tr_probs, base_val_probs)

    # 7. LogSumExp Fusion with Specialists
    combiner = LogSumExpCombiner(default_alpha=0.15)
    fused_tr_probs = combiner.predict_proba(base_tr_probs, spec_tr_probs, alpha_dict=0.15)
    fused_val_probs = combiner.predict_proba(base_val_probs, spec_val_probs, alpha_dict=0.15)
    models_eval["Full Ensemble (Base Blend + Specialists)"] = eval_probs(fused_tr_probs, fused_val_probs)

    # 8. Print Results Table
    print("\n" + "=" * 80)
    print(f"  FOLD 0 MODEL & ENSEMBLE PERFORMANCE SCOREBOARD")
    print("=" * 80)
    print(f"{'Model / Architecture':<42} | {'Train BA':<10} | {'Val BA':<10} | {'Val k≈2 LB':<10} | {'Gap':<6}")
    print("-" * 80)
    for name, (tr_ba, val_ba, k2_ba) in models_eval.items():
        gap = tr_ba - val_ba
        star = " 🔥" if "Ensemble" in name else ""
        print(f"{name:<42} | {tr_ba*100:6.2f}%    | {val_ba*100:6.2f}%    | {k2_ba*100:6.2f}%     | {gap*100:+5.1f}%{star}")
    print("=" * 80)

    # Family accuracy for Full Ensemble
    fused_val_pred = [ID_TO_LABEL[i] for i in np.argmax(fused_val_probs, axis=1)]
    print("\nProvider Family Accuracies (Full Ensemble on Val):")
    for fam_name, members in FAMILY_MEMBERS.items():
        fam_mask = np.isin(y_val_str, members)
        if np.sum(fam_mask) > 0:
            fam_true = np.array(y_val_str)[fam_mask]
            fam_pred = np.array(fused_val_pred)[fam_mask]
            fam_ba = compute_balanced_accuracy(fam_true, fam_pred)
            print(f"  {fam_name.upper():<10} ({len(members)} models, N={len(fam_true)}): {fam_ba*100:5.2f}%")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
