"""CLI Runner for Multi-Mode Optuna Ensemble Optimization.

Takes cached OOF predictions from base models and modular provider specialists,
executes LogSumExp Invariant Fusion, and optimizes weights, temperatures, and
residual alphas across 3 search modes (low: 25, medium: 75, high: 200 trials).
Saves study metrics to reports/optuna_study.json.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.data import load_train, find_data_dir
from src.labels import LABELS, LABEL_TO_ID
from src.features.tfidf import MultiViewTfidfExtractor
from src.models.baselines import CalibratedLogisticClassifier, CalibratedRidgeClassifier
from src.models.ensemble.tuner import OptunaEnsembleTuner
from scripts.train_specialists import run_specialist_cv


def ensure_cached_oofs(
    train_df: pd.DataFrame,
    artifacts_dir: Path,
    n_splits: int = 5,
) -> None:
    """Ensure all required base and specialist OOF files exist in artifacts/oof/."""
    oof_dir = artifacts_dir / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    n_samples = len(train_df)

    # 1. Base models: ridge and logistic
    base_files = [oof_dir / "ridge_oof.parquet", oof_dir / "logistic_oof.parquet"]
    base_missing = any(not f.is_file() for f in base_files)
    if not base_missing:
        # Check row count match
        base_missing = any(len(pd.read_parquet(f)) != n_samples for f in base_files)

    if base_missing:
        print("\n--- Generating Base Model OOF Predictions (Prompt-Disjoint CV) ---")
        texts = train_df["text"].values
        y = train_df["target"].values
        groups = train_df["prompt_id"].astype(str).values
        sample_ids = train_df["id"].astype(str).values
        models = train_df["model"].astype(str).values

        gkf = GroupKFold(n_splits=n_splits)
        oof_probs_lr = np.zeros((n_samples, len(LABELS)), dtype=np.float64)
        oof_probs_ridge = np.zeros((n_samples, len(LABELS)), dtype=np.float64)

        for fold, (train_idx, val_idx) in enumerate(gkf.split(train_df, y, groups)):
            tr_texts, val_texts = texts[train_idx], texts[val_idx]
            y_tr = y[train_idx]

            fe = MultiViewTfidfExtractor()
            X_tr = fe.fit_transform(tr_texts)
            X_val = fe.transform(val_texts)

            clf_lr = CalibratedLogisticClassifier(C=2.0)
            clf_lr.fit(X_tr, y_tr)
            oof_probs_lr[val_idx] = clf_lr.predict_proba(X_val)

            clf_ridge = CalibratedRidgeClassifier(alpha=1.0)
            clf_ridge.fit(X_tr, y_tr)
            oof_probs_ridge[val_idx] = clf_ridge.predict_proba(X_val)

            print(f"  Fold {fold + 1}/{n_splits} base models evaluated.")

        # Cache logistic OOF
        df_lr = pd.DataFrame(oof_probs_lr, columns=LABELS)
        df_lr["id"] = sample_ids
        df_lr["prompt_id"] = groups
        df_lr["target"] = models
        df_lr.to_parquet(oof_dir / "logistic_oof.parquet", index=False)
        print(f"  Cached: {oof_dir / 'logistic_oof.parquet'}")

        # Cache ridge OOF
        df_ridge = pd.DataFrame(oof_probs_ridge, columns=LABELS)
        df_ridge["id"] = sample_ids
        df_ridge["prompt_id"] = groups
        df_ridge["target"] = models
        df_ridge.to_parquet(oof_dir / "ridge_oof.parquet", index=False)
        print(f"  Cached: {oof_dir / 'ridge_oof.parquet'}")

    # 2. Provider specialist models
    specialist_files = ["claude_oof.parquet", "gpt_oof.parquet", "gemini_oof.parquet", "glm_oof.parquet"]
    spec_missing = any(not (oof_dir / f).is_file() for f in specialist_files)
    if not spec_missing:
        spec_missing = any(len(pd.read_parquet(oof_dir / f)) != n_samples for f in specialist_files)

    if spec_missing:
        print("\n--- Generating Provider Specialist OOF Predictions ---")
        run_specialist_cv(
            train_df=train_df,
            artifacts_dir=artifacts_dir,
            n_splits=n_splits,
        )


def main():
    parser = argparse.ArgumentParser(description="Multi-Mode Optuna Ensemble Weight & Residual Tuner.")
    parser.add_argument(
        "--mode",
        type=str,
        default="low",
        choices=["low", "medium", "high"],
        help="Search budget mode: low (25 trials), medium (75 trials), high (200 trials).",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Path to data directory containing train.csv.",
    )
    parser.add_argument(
        "--artifacts_dir",
        type=str,
        default="artifacts",
        help="Directory storing OOF cache and model checkpoints.",
    )
    parser.add_argument(
        "--report_path",
        type=str,
        default="reports/optuna_study.json",
        help="Destination path for study results JSON.",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="composite",
        choices=["composite", "k2", "balanced_accuracy"],
        help="Optimization metric objective.",
    )
    parser.add_argument(
        "--k2_iterations",
        type=int,
        default=50,
        help="Subsampling iterations for simulated k≈2 metric.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose Optuna trial logging.",
    )
    args = parser.parse_args()

    artifacts_dir = Path(args.artifacts_dir)
    report_path = Path(args.report_path)
    data_dir = Path(args.data_dir) if args.data_dir else find_data_dir()

    print(f"Loading dataset from: {data_dir}")
    train_df = load_train(data_dir)
    print(f"Total passages loaded: {len(train_df)}")

    # Ensure OOF artifacts are present
    ensure_cached_oofs(train_df, artifacts_dir=artifacts_dir)

    # Initialize tuner and load cached OOFs
    tuner = OptunaEnsembleTuner(
        artifacts_dir=artifacts_dir,
        report_path=report_path,
        seed=42,
    )
    oof_dir = artifacts_dir / "oof"
    base_dict, spec_dict, y_true, groups, _ = tuner.load_cached_oofs(oof_dir)

    print(f"\n==================================================")
    print(f"  Running Optuna Ensemble Tuner (Mode: {args.mode.upper()})")
    print(f"  Trials Budget: {tuner.get_trials_for_mode(args.mode)}")
    print(f"  Base Models:   {', '.join(base_dict.keys())}")
    print(f"  Specialists:   {', '.join(spec_dict.keys())}")
    print(f"  Metric Target: {args.metric}")
    print(f"==================================================")

    results = tuner.tune(
        base_probs=base_dict,
        specialist_probs=spec_dict,
        y_true=y_true,
        groups=groups,
        mode=args.mode,
        metric=args.metric,
        k2_iterations=args.k2_iterations,
        verbose=args.verbose,
    )

    metrics = results["metrics"]
    weights = results["weights"]

    print("\n==================================================")
    print("           OPTUNA TUNING STUDY SUMMARY")
    print("==================================================")
    print(f"  Baseline Balanced Accuracy:       {metrics['baseline_balanced_accuracy']:.4f}")
    print(f"  Tuned Balanced Accuracy:          {metrics['tuned_balanced_accuracy']:.4f} (Δ: {metrics['delta_balanced_accuracy']:+.4f})")
    print(f"  Baseline Hidden-Test (k≈2) BA:    {metrics['baseline_k2_balanced_accuracy']:.4f}")
    print(f"  Tuned Hidden-Test (k≈2) BA:       {metrics['tuned_k2_balanced_accuracy']:.4f} (Δ: {metrics['delta_k2_balanced_accuracy']:+.4f})")
    print("--------------------------------------------------")
    print("  Optimal Base Model Weights:")
    for k, v in weights["base"].items():
        print(f"    - {k:<12}: {v:.4f}")
    print("  Optimal Specialist Residual Alphas:")
    for k, v in weights["alpha"].items():
        print(f"    - {k:<12}: {v:.4f}")
    print("--------------------------------------------------")
    print(f"  Study artifacts written to: {report_path.resolve()}")


if __name__ == "__main__":
    main()
