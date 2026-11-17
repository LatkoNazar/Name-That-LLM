"""5-Fold Prompt-Disjoint Cross-Validation baseline pipeline."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.labels import LABELS, ID_TO_LABEL
from src.data import load_train, normalize_text
from src.metrics import evaluate_predictions
from src.features.tfidf import MultiViewTfidfExtractor
from src.features.stylometry import extract_stylometry_matrix
from src.models.baselines import CalibratedLogisticClassifier, CalibratedRidgeClassifier
from src.models.sibling import apply_sibling_style_residual


def run_cv(data_dir: Path, use_sibling_style: bool = True):
    print(f"Loading data from: {data_dir}")
    train_df = load_train(data_dir)
    print(f"Total passages: {len(train_df)}, unique prompts: {train_df['prompt_id'].nunique()}")

    texts = train_df["text"].values
    y = train_df["target"].values
    groups = train_df["prompt_id"].values

    gkf = GroupKFold(n_splits=5)
    oof_probs_lr = np.zeros((len(train_df), len(LABELS)))
    oof_probs_ridge = np.zeros((len(train_df), len(LABELS)))

    print("\n--- Running 5-Fold Prompt-Disjoint CV ---")
    for fold, (train_idx, val_idx) in enumerate(gkf.split(train_df, y, groups)):
        tr_texts, val_texts = texts[train_idx], texts[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        # Multi-view TF-IDF extraction
        fe = MultiViewTfidfExtractor()
        X_tr = fe.fit_transform(tr_texts)
        X_val = fe.transform(val_texts)

        # 1. Logistic Regression
        clf_lr = CalibratedLogisticClassifier(C=2.0)
        clf_lr.fit(X_tr, y_tr)
        oof_probs_lr[val_idx] = clf_lr.predict_proba(X_val)

        # 2. Ridge Classifier
        clf_ridge = CalibratedRidgeClassifier(alpha=1.0)
        clf_ridge.fit(X_tr, y_tr)
        oof_probs_ridge[val_idx] = clf_ridge.predict_proba(X_val)

        fold_ba = evaluate_predictions(y_val, oof_probs_lr[val_idx])["balanced_accuracy"]
        print(f"  Fold {fold + 1}/5 - Val Balanced Accuracy (LR): {fold_ba:.4f}")

    print("\n=== Overall OOF Evaluation Suite ===")
    
    # Evaluate Multi-View Logistic Regression
    metrics_lr = evaluate_predictions(y, oof_probs_lr, groups)
    print(f"\n[Multi-View TF-IDF + Logistic Regression]")
    print(f"  Balanced Accuracy (Macro Recall): {metrics_lr['balanced_accuracy']:.4f}")
    print(f"  6-Lab Family Accuracy:           {metrics_lr['lab_accuracy']:.4f}")
    if "realistic_k2_ba" in metrics_lr:
        print(f"  Realistic Hidden-Test (k≈2) BA:   {metrics_lr['realistic_k2_ba']:.4f}")

    # Evaluate Ridge
    metrics_ridge = evaluate_predictions(y, oof_probs_ridge, groups)
    print(f"\n[Multi-View TF-IDF + Calibrated Ridge]")
    print(f"  Balanced Accuracy (Macro Recall): {metrics_ridge['balanced_accuracy']:.4f}")
    print(f"  6-Lab Family Accuracy:           {metrics_ridge['lab_accuracy']:.4f}")
    if "realistic_k2_ba" in metrics_ridge:
        print(f"  Realistic Hidden-Test (k≈2) BA:   {metrics_ridge['realistic_k2_ba']:.4f}")

    # Blend + Sibling Style Re-Ranking
    blend_probs = 0.5 * oof_probs_lr + 0.5 * oof_probs_ridge
    if use_sibling_style:
        refined_probs = apply_sibling_style_residual(
            blend_probs,
            train_texts=texts,
            test_texts=texts,
            y_train=y,
            max_alpha=0.08,
        )
        metrics_refined = evaluate_predictions(y, refined_probs, groups)
        print(f"\n[LR + Ridge Blend + Sibling Style Re-Ranking]")
        print(f"  Balanced Accuracy (Macro Recall): {metrics_refined['balanced_accuracy']:.4f}")
        print(f"  6-Lab Family Accuracy:           {metrics_refined['lab_accuracy']:.4f}")
        if "realistic_k2_ba" in metrics_refined:
            print(f"  Realistic Hidden-Test (k≈2) BA:   {metrics_refined['realistic_k2_ba']:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else None
    run_cv(data_dir)


if __name__ == "__main__":
    main()
