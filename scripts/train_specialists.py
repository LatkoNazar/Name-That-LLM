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
    extended_df: Optional[pd.DataFrame] = None,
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

        # Pool samples for this provider
        pool_texts = np.array([])
        pool_models = np.array([])
        pool_prompts = np.array([])
        if extended_df is not None:
            pool_sub = extended_df[extended_df["source"] == "open_pool"]
            pool_lab_mask = pool_sub["model"].isin(target_models)
            pool_texts = pool_sub.loc[pool_lab_mask, "text"].values
            pool_models = pool_sub.loc[pool_lab_mask, "model"].values
            pool_prompts = pool_sub.loc[pool_lab_mask, "prompt_id"].values
            print(f"  Augmenting with {len(pool_texts)} clean Open Pool samples for {provider.upper()}")

        # Prepare OOF probability matrix for ALL train_df rows
        oof_probs = np.zeros((n_samples, n_targets), dtype=np.float64)

        # Prompt-Disjoint K-Fold CV
        gkf = GroupKFold(n_splits=n_splits)
        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(gkf.split(train_df, models, prompt_ids)):
            # Specialist trains strictly on train_idx that belong to its lab (+ pool)
            lab_train_idx = [i for i in train_idx if lab_mask[i]]
            lab_val_idx = [i for i in val_idx if lab_mask[i]]

            if len(lab_train_idx) == 0:
                continue

            tr_texts = texts[lab_train_idx]
            tr_models = models[lab_train_idx]
            tr_prompts = prompt_ids[lab_train_idx]

            if len(pool_texts) > 0:
                tr_texts = np.concatenate([tr_texts, pool_texts])
                tr_models = np.concatenate([tr_models, pool_models])
                tr_prompts = np.concatenate([tr_prompts, pool_prompts])

            fold_spec = spec_cls()
            fold_spec.fit(
                X=tr_texts,
                y=tr_models,
                prompt_ids=tr_prompts,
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

        # 2. Train final estimator on full lab data (+ pool) and serialize
        final_spec = spec_cls()
        fit_texts = texts[lab_mask]
        fit_models = models[lab_mask]
        fit_prompts = prompt_ids[lab_mask]
        if len(pool_texts) > 0:
            fit_texts = np.concatenate([fit_texts, pool_texts])
            fit_models = np.concatenate([fit_models, pool_models])
            fit_prompts = np.concatenate([fit_prompts, pool_prompts])

        final_spec.fit(
            X=fit_texts,
            y=fit_models,
            prompt_ids=fit_prompts,
        )
        model_save_dir = models_dir / provider
        final_spec.save(model_save_dir)
        print(f"  Saved serialized model artifact to: {model_save_dir}/")

    return summary_metrics


def main():
    parser = argparse.ArgumentParser(description="Train Modular Provider Specialists with Prompt-Disjoint CV.")
    parser.add_argument("--data_dir", type=str, default=None, help="Directory containing train.csv.")
    parser.add_argument("--extended_data", type=str, default="data/processed/train_extended.parquet", help="Path to extended training parquet.")
    parser.add_argument("--artifacts_dir", type=str, default="artifacts", help="Base artifacts directory.")
    parser.add_argument("--n_splits", type=int, default=5, help="Number of GroupKFold splits.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else find_data_dir()
    artifacts_dir = Path(args.artifacts_dir)

    print(f"Loading data from: {data_dir}")
    train_df = load_train(data_dir)
    print(f"Total passages loaded: {len(train_df)}")

    extended_df = None
    if args.extended_data and Path(args.extended_data).is_file():
        print(f"Loading extended dataset from: {args.extended_data}")
        extended_df = pd.read_parquet(args.extended_data)
        print(f"Loaded {len(extended_df)} extended samples.")

    metrics = run_specialist_cv(
        train_df=train_df,
        artifacts_dir=artifacts_dir,
        n_splits=args.n_splits,
        extended_df=extended_df,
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
