"""Multimodal ensemble blend combining base log-probs, boundary judges, specialists, and Sinkhorn."""

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.special import softmax

from src.labels import FAMILY_MEMBERS, ID_TO_LABEL, LABEL_TO_ID
from src.models.ensemble.sinkhorn import SinkhornBalancer

DEFAULT_COMPONENT_WEIGHTS: Dict[str, float] = {
    "single": 0.000,
    "sc": 0.125,
    "dc": 0.152,
    "gauss_d": 0.043,
    "h4_wpca": 0.042,
    "h4_rd": 0.299,
    "h8_wpca": 0.029,
    "h8_rd": 0.270,
    "typo": 0.000,
    "qlora": 0.065,
    "deberta": 0.045,
    "glm_edge": 0.052,
    "op18": 0.554,
    "bpe6_svc": 0.106,
    "bpe6_nb_cal": 0.017,
    "cross_modernbert": 0.210,
    "cross_deberta": 0.205,
}

CONFUSION_GROUP_SPECS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("fable_glm3", ("claude-fable-5", "glm-5.3", "glm-5.3-flash")),
    ("gpt56_3", ("gpt-5.6-sol", "gpt-5.6-luna", "gpt-5.6-terra")),
    ("gemini_flash3", ("gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash")),
    ("kimi_gpt55", ("kimi-k3", "gpt-5.5")),
    ("claude_mid3", ("claude-opus-4-8", "claude-sonnet-5", "claude-opus-4-6")),
)


def _reweight_groups(P: np.ndarray, group_ids_list: Sequence[Sequence[int]], target_probs: np.ndarray, weight: float) -> None:
    if weight <= 0.0:
        return
    masses = [P[:, ids].sum(axis=1, keepdims=True) for ids in group_ids_list]
    total_mass = sum(masses)
    denom = np.maximum(total_mass, 1e-12)
    for idx, (ids, m_cur) in enumerate(zip(group_ids_list, masses)):
        blended = (1.0 - weight) * (m_cur / denom) + weight * target_probs[:, [idx]]
        P[:, ids] *= (total_mass * blended) / np.maximum(m_cur, 1e-12)


class MultimodalEnsembleBlend:
    """Blends component log-probabilities with cross-family judges, confusion specialists, and Sinkhorn."""

    def __init__(
        self,
        weights: Optional[Mapping[str, float]] = None,
        judge_weight: float = 0.20,
        specialist_weight: float = 0.45,
        sinkhorn_weight: float = 0.35,
        sinkhorn_iters: int = 30,
        openpool_spec_weight: float = 0.35,
        bpe_spec_weight: float = 0.15,
    ):
        self.weights: Dict[str, float] = dict(DEFAULT_COMPONENT_WEIGHTS if weights is None else weights)
        self.judge_weight = float(judge_weight)
        self.specialist_weight = float(specialist_weight)
        self.sinkhorn_weight = float(sinkhorn_weight)
        self.openpool_spec_weight = float(openpool_spec_weight)
        self.bpe_spec_weight = float(bpe_spec_weight)
        self.sinkhorn = SinkhornBalancer(max_iter=sinkhorn_iters, blend_weight=sinkhorn_weight)

        self._claude_ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["anthropic"]]
        self._glm_ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["zai"]]
        self._openai_ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["openai"]]
        self._qwen_ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["qwen"]]
        self._kimi_ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["moonshot"]]
        self._specialist_ids = {
            name: [LABEL_TO_ID[m] for m in members] for name, members in CONFUSION_GROUP_SPECS
        }

    def predict_proba(
        self,
        component_log_probs: Mapping[str, np.ndarray],
        claude_vs_glm: Optional[np.ndarray] = None,
        openai_qwen_kimi: Optional[np.ndarray] = None,
        specialist_probs: Optional[Mapping[str, np.ndarray]] = None,
        openpool_specialist_probs: Optional[Mapping[str, np.ndarray]] = None,
        bpe_specialist_probs: Optional[Mapping[str, np.ndarray]] = None,
    ) -> np.ndarray:
        active = [(self.weights[k], component_log_probs[k]) for k in self.weights if k in component_log_probs]
        if not active:
            raise ValueError("No matching component log-probabilities provided to MultimodalEnsembleBlend.")

        logits = sum(w * mat for w, mat in active)
        P = softmax(logits, axis=1).astype(np.float64)

        if claude_vs_glm is not None:
            _reweight_groups(P, [self._claude_ids, self._glm_ids], claude_vs_glm, self.judge_weight)

        if openai_qwen_kimi is not None:
            _reweight_groups(
                P,
                [self._openai_ids, self._qwen_ids, self._kimi_ids],
                openai_qwen_kimi,
                self.judge_weight,
            )

        if specialist_probs and self.specialist_weight > 0.0:
            sw = self.specialist_weight
            for name, ids in self._specialist_ids.items():
                if name not in specialist_probs:
                    continue
                a_op = self.openpool_spec_weight if (openpool_specialist_probs and name in openpool_specialist_probs) else 0.0
                a_bpe = self.bpe_spec_weight if (bpe_specialist_probs and name in bpe_specialist_probs) else 0.0
                a_base = max(0.0, 1.0 - a_op - a_bpe)
                spec_p = a_base * specialist_probs[name]
                if a_op > 0.0:
                    spec_p = spec_p + a_op * openpool_specialist_probs[name]
                if a_bpe > 0.0:
                    spec_p = spec_p + a_bpe * bpe_specialist_probs[name]
                mass = P[:, ids].sum(axis=1, keepdims=True)
                cur = P[:, ids] / np.maximum(mass, 1e-12)
                P[:, ids] = mass * ((1.0 - sw) * cur + sw * spec_p)

        return self.sinkhorn.balance(P)

    def predict_labels(
        self,
        component_log_probs: Mapping[str, np.ndarray],
        claude_vs_glm: Optional[np.ndarray] = None,
        openai_qwen_kimi: Optional[np.ndarray] = None,
        specialist_probs: Optional[Mapping[str, np.ndarray]] = None,
    ) -> np.ndarray:
        P = self.predict_proba(component_log_probs, claude_vs_glm, openai_qwen_kimi, specialist_probs)
        return np.array([ID_TO_LABEL[int(i)] for i in P.argmax(axis=1)], dtype=object)
