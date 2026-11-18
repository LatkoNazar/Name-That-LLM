"""Evaluation metrics for Name That LLM."""

import numpy as np
from typing import Dict, List, Optional
from sklearn.metrics import balanced_accuracy_score, accuracy_score
from src.labels import LABELS, LAB_OF, LABEL_TO_ID


def compute_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Official competition metric: Macro-Averaged Recall."""
    return float(balanced_accuracy_score(y_true, y_pred))


def compute_lab_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Lab/Family level accuracy (Anthropic, OpenAI, Google, ZAI, Qwen, Moonshot)."""
    true_labs = [LAB_OF[ID_TO_LABEL(i)] if isinstance(i, (int, np.integer)) else LAB_OF[i] for i in y_true]
    pred_labs = [LAB_OF[ID_TO_LABEL(i)] if isinstance(i, (int, np.integer)) else LAB_OF[i] for i in y_pred]
    return float(accuracy_score(true_labs, pred_labs))


def ID_TO_LABEL(idx: int) -> str:
    return LABELS[idx]


def simulate_k2_balanced_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: np.ndarray,
    n_iterations: int = 100,
    seed: int = 42,
) -> float:
    """Simulate realistic hidden-test conditions where each prompt only has k ≈ 2 passages.
    
    This metric has r = 0.91 correlation with the Kaggle Public Leaderboard,
    compared to only r = 0.13 correlation for full k=18 groups.
    """
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    k2_scores: List[float] = []

    for _ in range(n_iterations):
        selected_indices = []
        for g in unique_groups:
            g_indices = np.where(groups == g)[0]
            if len(g_indices) <= 2:
                selected_indices.extend(g_indices)
            else:
                # Randomly sample k=2 passages per prompt
                sampled = rng.choice(g_indices, size=2, replace=False)
                selected_indices.extend(sampled)
        
        idx = np.array(selected_indices)
        sub_score = balanced_accuracy_score(y_true[idx], y_pred[idx])
        k2_scores.append(sub_score)

    return float(np.mean(k2_scores))


def evaluate_predictions(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    groups: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute full benchmark evaluation suite."""
    y_pred = np.argmax(y_probs, axis=1)
    
    res = {
        "balanced_accuracy": compute_balanced_accuracy(y_true, y_pred),
        "lab_accuracy": compute_lab_accuracy(y_true, y_pred),
    }
    
    if groups is not None:
        res["realistic_k2_ba"] = simulate_k2_balanced_accuracy(y_true, y_pred, groups)
        
    return res
