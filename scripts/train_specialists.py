"""5-Fold Prompt-Disjoint Cross-Validation and artifact caching for Provider Specialists.

Trains 4 decoupled specialist models (Claude, GPT, Gemini, GLM) strictly on their
respective lab's data using 129 dense stylometric markers + prompt-centered residuals.
Serializes final models to artifacts/models/<provider>/ and caches OOF probability
matrices to artifacts/oof/<provider>_oof.parquet.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.data import load_train, find_data_dir
from src.metrics import compute_balanced_accuracy
from src.models.specialists import (
    ClaudeSpecialist,
    GPTSpecialist,
    GeminiSpecialist,
    GLMSpecialist,
)

SPECIALISTS = [
    ClaudeSpecialist,
    GPTSpecialist,
    GeminiSpecialist,
    GLMSpecialist,
]


def run_specialist_cv(
    train_df: pd.DataFrame,
    artifacts_dir: Path,
    n_splits: int = 5,
) -> Dict[str, Dict[str, float]]:
    """Execute Prompt-Disjoint CV for each provider specialist and cache artifacts."""
    oof_dir = artifacts_dir / "oof"
    models_dir = artifacts_dir / "models"
    oof_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    n_samples = len(train_df)
    sample_ids = train_df["id"].astype(str).values
    prompt_ids = train_df["prompt_id"].astype(str).values
    models = train_df["model"].astype(str).values
    texts = train_df["text"].values

    summary_metrics: Dict[str, Dict[str, float]] = {}

    for spec_cls in SPECIALISTS:
        dummy_spec = spec_cls()
        provider = dummy_spec.provider_name
        target_models = dummy_spec.target_models
        n_targets = len(target_models)
        chance_ba = 1.0 / n_targets

        print(f"\n==================================================")
        print(f"  Training Specialist: {provider.upper()} ({n_targets} models)")
        print(f"  Targets: {', '.join(target_models)}")
        print(f"==================================================")

        # Lab mask: which rows belong to this provider
        lab_mask = np.isin(models, target_models)
        n_lab_samples = int(np.sum(lab_mask))
        print(f"  Lab samples: {n_lab_samples} / {n_samples} total passages")

        # Prepare OOF probability matrix for ALL train_df rows
        oof_probs = np.zeros((n_samples, n_targets), dtype=np.float64)

        # Prompt-Disjoint K-Fold CV
        gkf = GroupKFold(n_splits=n_splits)
        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(gkf.split(train_df, models, prompt_ids)):
            # Specialist trains strictly on train_idx that belong to its lab
            lab_train_idx = [i for i in train_idx if lab_mask[i]]
            lab_val_idx = [i for i in val_idx if lab_mask[i]]

            if len(lab_train_idx) == 0:
                continue

            fold_spec = spec_cls()
            fold_spec.fit(
                X=texts[lab_train_idx],
                y=models[lab_train_idx],
                prompt_ids=prompt_ids[lab_train_idx],
            )

            # Predict OOF probabilities for all validation samples
            val_probs = fold_spec.predict_proba(
                X=texts[val_idx],
                prompt_ids=prompt_ids[val_idx],
            )
            oof_probs[val_idx] = val_probs

            # Evaluate fold score on lab validation passages
            if len(lab_val_idx) > 0:
                local_preds = np.argmax(oof_probs[lab_val_idx], axis=1)
                local_y = [target_models.index(m) for m in models[lab_val_idx]]
                f_score = compute_balanced_accuracy(np.asarray(local_y), local_preds)
                fold_scores.append(f_score)
                print(f"    Fold {fold + 1}/{n_splits} - Within-family BA: {f_score:.4f}")

        # Overall OOF balanced accuracy on lab passages
        lab_indices = np.where(lab_mask)[0]
        lab_oof_preds = np.argmax(oof_probs[lab_indices], axis=1)
        lab_true_idx = np.array([target_models.index(m) for m in models[lab_indices]])
        overall_ba = compute_balanced_accuracy(lab_true_idx, lab_oof_preds)

        print(f"  --> Mean CV Within-Family BA: {np.mean(fold_scores):.4f}")
        print(f"  --> Overall OOF Within-Family BA: {overall_ba:.4f} (Chance: {chance_ba:.4f})")

        summary_metrics[provider] = {
            "balanced_accuracy": float(overall_ba),
            "chance_baseline": float(chance_ba),
            "n_samples": n_lab_samples,
        }

        # 1. Cache OOF Parquet with string sample IDs
        oof_dict = {
            "id": sample_ids,
            "prompt_id": prompt_ids,
        }
        for col_idx, model_name in enumerate(target_models):
            oof_dict[model_name] = oof_probs[:, col_idx]

        oof_df = pd.DataFrame(oof_dict)
        # Explicitly ensure string dtype for IDs
        oof_df["id"] = oof_df["id"].astype(str)
        oof_df["prompt_id"] = oof_df["prompt_id"].astype(str)

        oof_path = oof_dir / f"{provider}_oof.parquet"
        oof_df.to_parquet(oof_path, index=False)
        print(f"  Cached OOF probabilities to: {oof_path} (shape: {oof_df.shape})")

        # 2. Train final estimator on full lab data and serialize
        final_spec = spec_cls()
        final_spec.fit(
            X=texts[lab_mask],
            y=models[lab_mask],
            prompt_ids=prompt_ids[lab_mask],
        )
        model_save_dir = models_dir / provider
        final_spec.save(model_save_dir)
        print(f"  Saved serialized model artifact to: {model_save_dir}/")

    return summary_metrics


def main():
    parser = argparse.ArgumentParser(description="Train Modular Provider Specialists with Prompt-Disjoint CV.")
    parser.add_argument("--data_dir", type=str, default=None, help="Directory containing train.csv.")
    parser.add_argument("--artifacts_dir", type=str, default="artifacts", help="Base artifacts directory.")
    parser.add_argument("--n_splits", type=int, default=5, help="Number of GroupKFold splits.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else find_data_dir()
    artifacts_dir = Path(args.artifacts_dir)

    print(f"Loading data from: {data_dir}")
    train_df = load_train(data_dir)
    print(f"Total passages loaded: {len(train_df)}")

    metrics = run_specialist_cv(
        train_df=train_df,
        artifacts_dir=artifacts_dir,
        n_splits=args.n_splits,
    )

    print("\n==================================================")
    print("       FINAL SPECIALIST BENCHMARK SUMMARY")
    print("==================================================")
    for provider, m in metrics.items():
        diff = m["balanced_accuracy"] - m["chance_baseline"]
        print(
            f"  {provider.upper():<10} | BA: {m['balanced_accuracy']:.4f} "
            f"| Chance: {m['chance_baseline']:.4f} | Delta: +{diff*100:.2f}%"
        )


if __name__ == "__main__":
    main()
