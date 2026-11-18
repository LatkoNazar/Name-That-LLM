"""Multi-mode Optuna Bayesian Tuner for LogSumExp Ensemble Optimization.

Optimizes ensemble weights, temperature scaling, and provider specialist residual
factors to maximize Prompt-Disjoint Balanced Accuracy and simulated k≈2 subsampled
Balanced Accuracy on cached Out-Of-Fold (OOF) probability matrices.
"""

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
import json
import warnings
import numpy as np
import pandas as pd
import optuna

from src.labels import LABELS, FAMILY_MEMBERS, LABEL_TO_ID
from src.metrics import compute_balanced_accuracy, simulate_k2_balanced_accuracy
from src.models.ensemble.combiner import LogSumExpCombiner


class OptunaEnsembleTuner:
    """Multi-mode Bayesian Hyperparameter and Weight Optimizer.

    Runs TPE optimization over cached Out-Of-Fold prediction matrices.
    """

    MODE_TRIALS: Dict[str, int] = {
        "low": 25,
        "medium": 75,
        "high": 200,
    }

    def __init__(
        self,
        artifacts_dir: Union[str, Path] = "artifacts",
        report_path: Union[str, Path] = "reports/optuna_study.json",
        seed: int = 42,
    ):
        self.artifacts_dir = Path(artifacts_dir)
        self.report_path = Path(report_path)
        self.seed = seed
        self.combiner = LogSumExpCombiner()

    def get_trials_for_mode(self, mode: str) -> int:
        """Return trial budget for search mode."""
        norm_mode = mode.lower().strip()
        if norm_mode not in self.MODE_TRIALS:
            raise ValueError(
                f"Invalid search mode '{mode}'. Supported modes: {list(self.MODE_TRIALS.keys())}."
            )
        return self.MODE_TRIALS[norm_mode]

    def load_cached_oofs(
        self,
        oof_dir: Optional[Union[str, Path]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, np.ndarray, pd.DataFrame]:
        """Load cached OOF parquet files with string IDs and return standardized matrices.

        Returns:
            base_dict: Dict mapping base model names to (N, 18) float64 probability matrices.
            spec_dict: Dict mapping provider names to (N, K) float64 probability matrices.
            y_true: (N,) int64 ground truth label indices [0..17].
            groups: (N,) string prompt IDs.
            meta_df: DataFrame with string 'id', 'prompt_id', and 'target'.
        """
        dir_path = Path(oof_dir) if oof_dir is not None else self.artifacts_dir / "oof"
        if not dir_path.is_dir():
            raise FileNotFoundError(f"OOF cache directory not found: {dir_path}")

        base_dict: Dict[str, np.ndarray] = {}
        spec_dict: Dict[str, np.ndarray] = {}
        meta_df: Optional[pd.DataFrame] = None
        y_true: Optional[np.ndarray] = None
        groups: Optional[np.ndarray] = None

        # Check for base models
        for base_name in ["ridge", "logistic", "deberta"]:
            p = dir_path / f"{base_name}_oof.parquet"
            if p.is_file():
                df = pd.read_parquet(p)
                # Ensure string IDs
                df["id"] = df["id"].astype(str)
                df["prompt_id"] = df["prompt_id"].astype(str)
                if meta_df is None:
                    meta_df = df[["id", "prompt_id"]].copy()
                    groups = df["prompt_id"].values
                    if "target" in df.columns:
                        if df["target"].dtype.kind in ("U", "S", "O"):
                            y_true = np.array([LABEL_TO_ID[m] for m in df["target"].values], dtype=np.int64)
                        else:
                            y_true = df["target"].to_numpy(dtype=np.int64)
                base_dict[base_name] = df[LABELS].to_numpy(dtype=np.float64)

        # Check for specialists
        for provider, members in [
            ("claude", FAMILY_MEMBERS["anthropic"]),
            ("gpt", FAMILY_MEMBERS["openai"]),
            ("gemini", FAMILY_MEMBERS["google"]),
            ("glm", FAMILY_MEMBERS["zai"]),
        ]:
            p = dir_path / f"{provider}_oof.parquet"
            if p.is_file():
                df = pd.read_parquet(p)
                df["id"] = df["id"].astype(str)
                df["prompt_id"] = df["prompt_id"].astype(str)
                if meta_df is None:
                    meta_df = df[["id", "prompt_id"]].copy()
                    groups = df["prompt_id"].values
                spec_dict[provider] = df[members].to_numpy(dtype=np.float64)

        if not base_dict:
            raise FileNotFoundError(f"No base model OOF files found in {dir_path}.")

        if y_true is None:
            raise ValueError("Target labels not found in OOF parquet files.")

        assert groups is not None
        assert meta_df is not None

        return base_dict, spec_dict, y_true, groups, meta_df

    def tune(
        self,
        base_probs: Union[np.ndarray, Dict[str, np.ndarray]],
        specialist_probs: Dict[str, np.ndarray],
        y_true: np.ndarray,
        groups: np.ndarray,
        mode: Literal["low", "medium", "high"] = "low",
        metric: Literal["composite", "k2", "balanced_accuracy"] = "composite",
        k2_iterations: int = 50,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """Execute Bayesian Optimization on cached OOF probability matrices.

        Args:
            base_probs: Dict of base model OOF probabilities (e.g. {'ridge': ..., 'logistic': ...})
                or single (N, 18) array.
            specialist_probs: Dict of specialist OOF probabilities.
            y_true: (N,) ground-truth targets (integer indices [0..17] or string labels).
            groups: (N,) prompt_id strings for prompt-disjoint group validation.
            mode: Search budget mode ('low': 25, 'medium': 75, 'high': 200).
            metric: Optimization objective ('composite', 'k2', 'balanced_accuracy').
            k2_iterations: Iterations for simulate_k2_balanced_accuracy per trial.
            verbose: Optuna logging verbosity.

        Returns:
            Dictionary with best_params, best_value, metrics, score_progression, and weights.
        """
        n_trials = self.get_trials_for_mode(mode)

        # Standardize y_true to integer indices
        y_arr = np.asarray(y_true)
        if y_arr.dtype.kind in ("U", "S", "O"):
            y_int = np.array([LABEL_TO_ID[m] for m in y_arr], dtype=np.int64)
        else:
            y_int = y_arr.astype(np.int64)

        groups_arr = np.asarray(groups, dtype=str)

        # Identify base model keys
        if isinstance(base_probs, dict):
            base_keys = list(base_probs.keys())
        else:
            base_keys = ["base"]
            base_probs = {"base": base_probs}

        specialist_keys = list(specialist_probs.keys())

        # Baseline evaluation (equal weighting of base models, no specialist re-ranking)
        combiner = self.combiner
        init_fused = combiner.fuse(
            base_probs=base_probs,
            specialist_probs={},
            alpha=0.0,
        )
        init_preds = np.argmax(init_fused, axis=1)
        base_ba = compute_balanced_accuracy(y_int, init_preds)
        base_k2 = simulate_k2_balanced_accuracy(y_int, init_preds, groups_arr, n_iterations=k2_iterations, seed=self.seed)

        score_progression: List[Dict[str, Any]] = []

        def objective(trial: optuna.Trial) -> float:
            # 1. Base model weights
            if len(base_keys) == 1:
                weights = {base_keys[0]: 1.0}
            elif len(base_keys) == 2 and "ridge" in base_keys and ("logistic" in base_keys or "lr" in base_keys):
                w_ridge = trial.suggest_float("ridge_weight", 0.0, 1.0)
                other_key = "logistic" if "logistic" in base_keys else "lr"
                weights = {"ridge": w_ridge, other_key: 1.0 - w_ridge}
            else:
                raw_w = {k: trial.suggest_float(f"weight_{k}", 0.01, 1.0) for k in base_keys}
                tot = sum(raw_w.values())
                weights = {k: v / tot for k, v in raw_w.items()}

            # 2. Temperature scaling
            t_global = trial.suggest_float("temperature_global", 0.5, 2.0)
            t_spec = trial.suggest_float("temperature_specialist", 0.5, 2.0)

            # 3. Provider residual alphas
            alpha_dict: Dict[str, float] = {}
            for k in specialist_keys:
                alpha_dict[k] = trial.suggest_float(f"alpha_{k}", 0.0, 0.5)

            # 4. Fused predictions
            fused_probs = combiner.fuse(
                base_probs=base_probs,
                specialist_probs=specialist_probs,
                weights=weights,
                alpha=alpha_dict,
                temperatures={
                    "temperature_global": t_global,
                    "temperature_specialist": t_spec,
                },
            )

            preds = np.argmax(fused_probs, axis=1)
            trial_ba = compute_balanced_accuracy(y_int, preds)
            trial_k2 = simulate_k2_balanced_accuracy(
                y_int,
                preds,
                groups_arr,
                n_iterations=k2_iterations,
                seed=self.seed + trial.number,
            )

            if metric == "balanced_accuracy":
                val = trial_ba
            elif metric == "k2":
                val = trial_k2
            else:
                val = 0.5 * trial_ba + 0.5 * trial_k2

            trial.set_user_attr("balanced_accuracy", trial_ba)
            trial.set_user_attr("k2_balanced_accuracy", trial_k2)

            score_progression.append({
                "trial": trial.number,
                "value": float(val),
                "balanced_accuracy": float(trial_ba),
                "k2_balanced_accuracy": float(trial_k2),
                "params": trial.params,
            })

            return float(val)

        if not verbose:
            optuna.logging.set_verbosity(optuna.logging.WARNING)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            sampler = optuna.samplers.TPESampler(seed=self.seed)
            study = optuna.create_study(direction="maximize", sampler=sampler)
            study.optimize(objective, n_trials=n_trials)

        best_trial = study.best_trial
        best_ba = float(best_trial.user_attrs.get("balanced_accuracy", best_trial.value))
        best_k2 = float(best_trial.user_attrs.get("k2_balanced_accuracy", best_trial.value))

        # Reconstruct structured weights
        best_params = best_trial.params
        if len(base_keys) == 2 and "ridge" in base_keys and ("logistic" in base_keys or "lr" in base_keys):
            other_key = "logistic" if "logistic" in base_keys else "lr"
            w_ridge = best_params.get("ridge_weight", 0.5)
            final_base_weights = {"ridge": w_ridge, other_key: 1.0 - w_ridge}
        else:
            raw_w = {k: best_params.get(f"weight_{k}", 1.0 / len(base_keys)) for k in base_keys}
            tot = sum(raw_w.values()) if sum(raw_w.values()) > 0 else 1.0
            final_base_weights = {k: v / tot for k, v in raw_w.items()}

        final_alphas = {k: best_params.get(f"alpha_{k}", 0.10) for k in specialist_keys}

        report_data = {
            "best_params": best_params,
            "best_value": float(best_trial.value),
            "best_trial_number": int(best_trial.number),
            "mode": mode,
            "n_trials": n_trials,
            "metric": metric,
            "metrics": {
                "baseline_balanced_accuracy": float(base_ba),
                "baseline_k2_balanced_accuracy": float(base_k2),
                "tuned_balanced_accuracy": float(best_ba),
                "tuned_k2_balanced_accuracy": float(best_k2),
                "delta_balanced_accuracy": float(best_ba - base_ba),
                "delta_k2_balanced_accuracy": float(best_k2 - base_k2),
            },
            "weights": {
                "base": final_base_weights,
                "alpha": final_alphas,
            },
            "score_progression": score_progression,
        }

        # Save to reports/optuna_study.json
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.report_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)

        return report_data
