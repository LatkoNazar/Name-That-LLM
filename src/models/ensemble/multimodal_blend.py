"""Multimodal ensemble blend combining base log-probs, boundary judge, specialists, and Sinkhorn."""

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from src.labels import FAMILY_MEMBERS, ID_TO_LABEL, LABEL_TO_ID
from src.models.ensemble.assignment import distinct_assignment
from src.models.ensemble.sinkhorn import SinkhornBalancer

DEFAULT_COMPONENT_WEIGHTS: Dict[str, float] = {
    "single": 0.000,
    "sc": 0.130,
    "dc": 0.155,
    "gauss_d": 0.045,
    "h4_wpca": 0.042,
    "h4_rd": 0.305,
    "h8_wpca": 0.025,
    "h8_rd": 0.275,
    "qlora": 0.068,
    "deberta": 0.048,
    "glm_edge": 0.055,
    "op18": 0.620,
    "cross_modernbert": 0.215,
    "cross_deberta": 0.210,
}

K2_COMPONENT_WEIGHTS: Dict[str, float] = {
    "single": 0.0000,
    "sc": 0.1112,
    "dc": 0.0154,
    "gauss_d": 0.0419,
    "h4_wpca": 0.0105,
    "h4_rd": 0.0447,
    "h8_wpca": 0.0016,
    "h8_rd": 0.3717,
    "qlora": 0.0255,
    "deberta": 0.0203,
    "glm_edge": 0.0048,
    "op18": 0.2169,
    "cross_modernbert": 0.0264,
    "cross_deberta": 0.1091,
}

CONFUSION_GROUP_SPECS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("fable_glm3", ("claude-fable-5", "glm-5.3", "glm-5.3-flash")),
    ("gpt56_3", ("gpt-5.6-sol", "gpt-5.6-luna", "gpt-5.6-terra")),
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


def fit_class_weights(
    component_log_probs: Mapping[str, np.ndarray],
    y: np.ndarray,
    keys: Optional[Sequence[str]] = None,
    reg_global: float = 1e-3,
    reg_delta: float = 0.12,
) -> Tuple[Tuple[str, ...], np.ndarray]:
    """Fit global log-linear weights plus L2-regularized per-class calibration offsets (18 x M)."""
    ordered = tuple(k for k in (DEFAULT_COMPONENT_WEIGHTS if keys is None else keys) if k in component_log_probs)
    if not ordered:
        raise ValueError("No matching component log-probabilities provided to fit_class_weights.")

    mats = np.stack([np.asarray(component_log_probs[k], dtype=np.float64) for k in ordered], axis=0)
    m_cnt, n_rows, n_cls = mats.shape
    y_arr = np.asarray(y, dtype=np.int64)
    y_oh = np.eye(n_cls, dtype=np.float64)[y_arr]
    row_idx = np.arange(n_rows)

    def _obj_global(w: np.ndarray) -> Tuple[float, np.ndarray]:
        p = softmax(np.tensordot(w, mats, axes=([0], [0])), axis=1)
        loss = float(-np.mean(np.log(np.clip(p[row_idx, y_arr], 1e-12, 1.0))) + reg_global * np.sum(w ** 2))
        grad = np.einsum("nc,mnc->m", (p - y_oh) / n_rows, mats) + 2.0 * reg_global * w
        return loss, grad

    w_glob = minimize(_obj_global, np.full(m_cnt, 0.15), jac=True, method="L-BFGS-B", bounds=[(0.0, 2.0)] * m_cnt).x
    if reg_delta <= 0.0:
        return ordered, np.broadcast_to(w_glob[None, :], (n_cls, m_cnt)).copy()

    def _obj_class(flat: np.ndarray) -> Tuple[float, np.ndarray]:
        delta = flat.reshape(n_cls, m_cnt)
        p = softmax(np.einsum("cm,mnc->nc", w_glob[None, :] + delta, mats), axis=1)
        loss = float(-np.mean(np.log(np.clip(p[row_idx, y_arr], 1e-12, 1.0))) + reg_delta * np.sum(delta ** 2))
        grad = np.einsum("nc,mnc->cm", (p - y_oh) / n_rows, mats) + 2.0 * reg_delta * delta
        return loss, grad.ravel()

    delta = minimize(_obj_class, np.zeros(n_cls * m_cnt, dtype=np.float64), jac=True, method="L-BFGS-B").x
    return ordered, w_glob[None, :] + delta.reshape(n_cls, m_cnt)


class MultimodalEnsembleBlend:
    """Blends component log-probabilities with cross-family judge, confusion specialists, and Sinkhorn."""

    def __init__(
        self,
        weights: Optional[Mapping[str, float]] = None,
        class_weights: Optional[Tuple[Sequence[str], np.ndarray]] = None,
        judge_weight: float = 0.20,
        specialist_weight: float = 0.45,
        sinkhorn_weight: float = 0.45,
        sinkhorn_temperature: float = 1.8,
        sinkhorn_iters: int = 50,
        openpool_spec_weight: float = 0.35,
    ):
        self.weights: Dict[str, float] = dict(DEFAULT_COMPONENT_WEIGHTS if weights is None else weights)
        self.class_weights = class_weights
        self.judge_weight = float(judge_weight)
        self.specialist_weight = float(specialist_weight)
        self.sinkhorn_weight = float(sinkhorn_weight)
        self.sinkhorn_temperature = float(sinkhorn_temperature)
        self.openpool_spec_weight = float(openpool_spec_weight)
        self.sinkhorn = SinkhornBalancer(
            max_iter=sinkhorn_iters,
            blend_weight=sinkhorn_weight,
            temperature=sinkhorn_temperature,
        )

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
    ) -> np.ndarray:
        if self.class_weights is not None:
            keys, w_mat = self.class_weights
            idx = [i for i, k in enumerate(keys) if k in component_log_probs]
            if not idx:
                raise ValueError("No matching component log-probabilities provided to MultimodalEnsembleBlend.")
            mats = np.stack([component_log_probs[keys[i]] for i in idx], axis=0)
            logits = np.einsum("cm,mnc->nc", w_mat[:, idx], mats)
        else:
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
                a_base = max(0.0, 1.0 - a_op)
                spec_p = a_base * specialist_probs[name]
                if a_op > 0.0:
                    spec_p = spec_p + a_op * openpool_specialist_probs[name]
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
        openpool_specialist_probs: Optional[Mapping[str, np.ndarray]] = None,
        clusters=None,
        distinct: bool = False,
    ) -> np.ndarray:
        P = self.predict_proba(
            component_log_probs, claude_vs_glm, openai_qwen_kimi, specialist_probs,
            openpool_specialist_probs=openpool_specialist_probs,
        )
        if distinct and clusters is not None:
            ids = distinct_assignment(P, clusters)
        else:
            ids = P.argmax(axis=1)
        return np.array([ID_TO_LABEL[int(i)] for i in ids], dtype=object)
