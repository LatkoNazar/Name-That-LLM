"""LogSumExp probability-conserving ensemble combiner for frontier LLM classification.

Preserves the fundamental probability conservation invariant:
    sum_{m in Provider} P_fused(m | x) == sum_{m in Provider} P_global(m | x)

Local specialist re-rankings refine sibling model discriminability within provider
families (Anthropic, OpenAI, Google, ZAI) without altering the global provider
confidence mass.
"""

from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from src.labels import LABELS, FAMILY_MEMBERS, LABEL_TO_ID


PROVIDER_FAMILY_MAP: Dict[str, str] = {
    "claude": "anthropic",
    "anthropic": "anthropic",
    "gpt": "openai",
    "openai": "openai",
    "gemini": "google",
    "google": "google",
    "glm": "zai",
    "zai": "zai",
}


class LogSumExpCombiner:
    """Invariant LogSumExp ensemble combiner.

    Merges global baseline probability predictions with provider specialist
    re-rankings while guaranteeing mathematical probability conservation.
    """

    def __init__(
        self,
        default_alpha: float = 0.10,
        default_temp_global: float = 1.0,
        default_temp_specialist: float = 1.0,
    ):
        self.default_alpha = default_alpha
        self.default_temp_global = default_temp_global
        self.default_temp_specialist = default_temp_specialist

    def _extract_matrix(self, X: Union[np.ndarray, pd.DataFrame], expected_cols: Optional[Sequence[str]] = None) -> np.ndarray:
        """Extract float64 2D numpy array from array or DataFrame."""
        if isinstance(X, pd.DataFrame):
            if expected_cols is not None:
                # Filter to columns that exist in expected_cols
                valid_cols = [c for c in expected_cols if c in X.columns]
                if len(valid_cols) == len(expected_cols):
                    return X[list(expected_cols)].to_numpy(dtype=np.float64)
            # Default: select all numeric columns
            numeric_cols = [c for c in X.columns if c not in ("id", "prompt_id", "text", "model", "target")]
            return X[numeric_cols].to_numpy(dtype=np.float64)
        return np.asarray(X, dtype=np.float64)

    def _apply_temperature_scaling(self, probs: np.ndarray, temp: float, eps: float = 1e-15) -> np.ndarray:
        """Calibrate probabilities using temperature scaling in logit space."""
        if abs(temp - 1.0) < 1e-6 or temp <= 0:
            return probs
        logits = np.log(np.clip(probs, eps, 1.0)) / temp
        lse = logsumexp(logits, axis=-1, keepdims=True)
        return np.exp(logits - lse)

    def predict_proba(
        self,
        P_global: Union[np.ndarray, pd.DataFrame],
        specialists_dict: Dict[str, Union[np.ndarray, pd.DataFrame]],
        alpha_dict: Optional[Union[float, Dict[str, float]]] = None,
        temperatures: Optional[Dict[str, float]] = None,
        eps: float = 1e-15,
    ) -> np.ndarray:
        """Re-rank global probabilities using provider specialists while conserving provider mass.

        Args:
            P_global: (N, 18) baseline probability distribution across all LABELS.
            specialists_dict: Dict mapping provider names ('claude', 'gpt', 'gemini', 'glm')
                to (N, K) local probability matrices.
            alpha_dict: Residual blend factor in [0.0, 1.0] per provider or scalar.
            temperatures: Calibration temperatures {'temperature_global': float,
                'temperature_specialist': float, '<provider>': float}.
            eps: Epsilon floor for numerical stability in log space.

        Returns:
            P_fused: (N, 18) fused probability matrix strictly summing to 1.0 per row.
        """
        P_base = self._extract_matrix(P_global, expected_cols=LABELS).copy()
        n_samples, n_classes = P_base.shape
        if n_classes != len(LABELS):
            raise ValueError(f"Expected {len(LABELS)} classes in P_global, got {n_classes}.")

        P_fused = P_base.copy()

        # Parse alpha dict
        if alpha_dict is None:
            alpha_map: Dict[str, float] = {}
        elif isinstance(alpha_dict, (int, float)):
            alpha_map = {k: float(alpha_dict) for k in specialists_dict.keys()}
        else:
            alpha_map = {k: float(v) for k, v in alpha_dict.items()}

        t_global = self.default_temp_global
        if temperatures is not None:
            t_global = temperatures.get("temperature_global", temperatures.get("global", t_global))

        # 2. Re-rank each provider family
        for provider_key, spec_input in specialists_dict.items():
            norm_key = provider_key.lower().strip()
            family_name = PROVIDER_FAMILY_MAP.get(norm_key)
            if family_name is None:
                continue

            target_models = FAMILY_MEMBERS.get(family_name, [])
            if not target_models:
                continue

            target_indices = [LABEL_TO_ID[m] for m in target_models]
            alpha_val = alpha_map.get(norm_key, alpha_map.get(family_name, self.default_alpha))
            alpha_val = float(np.clip(alpha_val, 0.0, 1.0))

            # Provider total probability mass per row in P_base
            P_provider_mass = P_base[:, target_indices].sum(axis=1, keepdims=True)  # (N, 1)

            if alpha_val <= 0.0 and abs(t_global - 1.0) < 1e-6:
                continue

            # Provider specialist probabilities
            spec_mat = self._extract_matrix(spec_input, expected_cols=target_models)
            if spec_mat.shape[1] != len(target_models):
                raise ValueError(
                    f"Specialist '{provider_key}' shape mismatch: expected {len(target_models)} cols, "
                    f"got {spec_mat.shape[1]}."
                )

            # Normalize specialist matrix rows if needed
            spec_sums = spec_mat.sum(axis=1, keepdims=True)
            spec_mat = np.where(spec_sums > 0, spec_mat / np.clip(spec_sums, eps, None), 1.0 / len(target_models))

            # Specialist temperature scaling
            t_spec = self.default_temp_specialist
            if temperatures is not None:
                t_spec = temperatures.get(
                    norm_key,
                    temperatures.get(
                        family_name,
                        temperatures.get("temperature_specialist", temperatures.get("specialist", t_spec)),
                    ),
                )

            # Relative baseline distribution within provider family
            p_base_local = np.where(
                P_provider_mass > 0,
                P_base[:, target_indices] / np.clip(P_provider_mass, eps, None),
                1.0 / len(target_models),
            )

            # LogSumExp fusion in logit space:
            # log p_local = (1 - alpha) * (log p_base_local / t_global) + alpha * (log spec_mat / t_spec)
            z_base = np.log(np.clip(p_base_local, eps, 1.0))
            if abs(t_global - 1.0) >= 1e-6 and t_global > 0:
                z_base = z_base / t_global

            z_spec = np.log(np.clip(spec_mat, eps, 1.0))
            if abs(t_spec - 1.0) >= 1e-6 and t_spec > 0:
                z_spec = z_spec / t_spec

            z_fused = (1.0 - alpha_val) * z_base + alpha_val * z_spec

            lse_local = logsumexp(z_fused, axis=-1, keepdims=True)
            p_local_fused = np.exp(z_fused - lse_local)

            # Conserve provider mass: P_fused(m) = P_provider_mass * p_local_fused(m)
            # If P_provider_mass is 0, all models in this family receive 0 mass.
            P_fused[:, target_indices] = np.where(
                P_provider_mass > 0,
                P_provider_mass * p_local_fused,
                0.0,
            )

        # Ensure simplex sum strictly equals 1.0 per row
        total_sums = P_fused.sum(axis=1, keepdims=True)
        P_fused = np.where(total_sums > 0, P_fused / total_sums, 1.0 / n_classes)
        return P_fused

    def fuse(
        self,
        base_probs: Union[np.ndarray, pd.DataFrame, Dict[str, Union[np.ndarray, pd.DataFrame]]],
        specialist_probs: Dict[str, Union[np.ndarray, pd.DataFrame]],
        weights: Optional[Dict[str, float]] = None,
        alpha: Optional[Union[float, Dict[str, float]]] = None,
        temperatures: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        """Blend base models and fuse with specialists preserving provider mass.

        Args:
            base_probs: Single (N, 18) array/DataFrame or Dict of base model outputs.
            specialist_probs: Dict of specialist probability matrices.
            weights: Optional blend weights for base models if base_probs is a Dict.
            alpha: Specialist residual factor (scalar or dict per provider).
            temperatures: Optional temperature scaling parameters.

        Returns:
            (N, 18) fused probability array.
        """
        if isinstance(base_probs, dict):
            if weights is None:
                # Uniform weighting across base models
                w_dict = {k: 1.0 / len(base_probs) for k in base_probs}
            else:
                total_w = sum(weights.values())
                if total_w <= 0:
                    raise ValueError(f"Base model weights must sum to > 0, got {total_w}.")
                w_dict = {k: weights.get(k, 0.0) / total_w for k in base_probs}

            P_global = None
            for name, mat in base_probs.items():
                w = w_dict.get(name, 0.0)
                if w <= 0.0:
                    continue
                extracted = self._extract_matrix(mat, expected_cols=LABELS)
                if P_global is None:
                    P_global = w * extracted
                else:
                    P_global += w * extracted

            if P_global is None:
                first_mat = next(iter(base_probs.values()))
                P_global = self._extract_matrix(first_mat, expected_cols=LABELS)
        else:
            P_global = self._extract_matrix(base_probs, expected_cols=LABELS)

        return self.predict_proba(
            P_global=P_global,
            specialists_dict=specialist_probs,
            alpha_dict=alpha,
            temperatures=temperatures,
        )
