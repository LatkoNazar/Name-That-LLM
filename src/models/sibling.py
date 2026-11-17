"""Sibling style residual calibration within model families.

Conserves total probability mass per lab family (logsumexp invariant) while
applying fine-grained stylometric re-ranking to disambiguate sibling models
(e.g., distinguishing between gpt-5.6-luna vs gpt-5.6-sol or claude-opus-4-6 vs claude-opus-4-8).
"""

import numpy as np
from typing import Sequence, List, Dict
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from src.labels import LABELS, LAB_OF, FAMILY_MEMBERS
from src.features.stylometry import extract_stylometry_matrix


def apply_sibling_style_residual(
    logits_or_probs: np.ndarray,
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    y_train: np.ndarray,
    max_alpha: float = 0.08,
) -> np.ndarray:
    """Apply conservative within-family sibling re-ranking."""
    probs = np.array(logits_or_probs, dtype=np.float64).copy()
    if np.any(probs < 0) or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
        probs = softmax(probs, axis=1)

    X_train_style = extract_stylometry_matrix(train_texts)
    X_test_style = extract_stylometry_matrix(test_texts)

    # Process each multi-model family
    for family, members in FAMILY_MEMBERS.items():
        if len(members) <= 1:
            continue  # Qwen and Moonshot only have 1 model, no sibling ambiguity

        member_indices = [LABELS.index(m) for m in members]
        train_mask = np.isin(y_train, member_indices)
        
        if sum(train_mask) < len(members) * 5:
            continue

        # Map global indices to local family indices
        local_y_train = np.array([member_indices.index(y) for y in y_train[train_mask]])
        
        # Fit local family stylometric classifier
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.01, max_iter=500, class_weight="balanced", random_state=42)
        )
        clf.fit(X_train_style[train_mask], local_y_train)
        
        # Local predicted log probabilities
        local_log_probs = clf.predict_log_proba(X_test_style)

        # Apply gentle residual adjustment to member probabilities
        sub_probs = probs[:, member_indices]
        family_mass = sub_probs.sum(axis=1, keepdims=True) + 1e-12

        # Normalize existing distribution within family
        normed_sub_probs = sub_probs / family_mass
        
        # Mix in stylometric residual
        updated_sub_probs = (1.0 - max_alpha) * normed_sub_probs + max_alpha * np.exp(local_log_probs)
        
        # Re-scale so total family mass remains strictly invariant
        probs[:, member_indices] = updated_sub_probs * family_mass

    # Final normalization
    probs = probs / probs.sum(axis=1, keepdims=True)
    return probs
