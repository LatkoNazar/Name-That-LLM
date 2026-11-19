"""Cross-family boundary judge separating closely confused provider clusters."""

from typing import Any, List, Optional, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.svm import LinearSVC

from src.features.centering import dense_group_center


def _scores_to_proba(scores: np.ndarray, n_classes: int, scale: float = 1.5) -> np.ndarray:
    if n_classes == 2:
        return softmax(np.column_stack([-scores, scores]) * scale, axis=1)
    return softmax(scores * scale, axis=1)


class BoundaryJudge:
    """Distinguishes 2 or 3 competing provider families using sparse, distributional, and neural views."""

    def __init__(self, family_ids: Sequence[int], random_state: int = 42):
        self.family_ids: List[int] = list(family_ids)
        self.n_classes = len(self.family_ids)
        self.random_state = random_state
        self.svc_: Optional[LinearSVC] = None
        self.lr_: Optional[LogisticRegression] = None
        self.emb_raw_ridge_: Optional[RidgeClassifier] = None
        self.emb_centered_ridge_: Optional[RidgeClassifier] = None

    def fit(
        self,
        X_sparse: sp.csr_matrix,
        X_dist_centered: np.ndarray,
        E_emb: np.ndarray,
        y_family: np.ndarray,
        groups: Sequence[Any],
    ) -> "BoundaryJudge":
        fam_map = {fid: idx for idx, fid in enumerate(self.family_ids)}
        mask = np.isin(y_family, self.family_ids)
        y_sub = np.array([fam_map[int(f)] for f in y_family[mask]], dtype=np.int64)

        self.svc_ = LinearSVC(C=0.3, class_weight="balanced", random_state=self.random_state).fit(
            X_sparse[mask], y_sub
        )
        self.lr_ = LogisticRegression(
            C=0.05, max_iter=500, class_weight="balanced", random_state=self.random_state
        ).fit(X_dist_centered[mask], y_sub)
        self.emb_raw_ridge_ = RidgeClassifier(
            alpha=10.0, class_weight="balanced", random_state=self.random_state
        ).fit(E_emb[mask], y_sub)
        Ec = dense_group_center(E_emb, groups)
        self.emb_centered_ridge_ = RidgeClassifier(
            alpha=10.0, class_weight="balanced", random_state=self.random_state
        ).fit(Ec[mask], y_sub)
        return self

    def predict_proba(
        self,
        X_sparse: sp.csr_matrix,
        X_dist_centered: np.ndarray,
        E_emb: np.ndarray,
        groups: Sequence[Any],
    ) -> np.ndarray:
        p1 = _scores_to_proba(self.svc_.decision_function(X_sparse), self.n_classes)
        p2 = self.lr_.predict_proba(X_dist_centered)
        p3 = _scores_to_proba(self.emb_raw_ridge_.decision_function(E_emb), self.n_classes)
        p4 = _scores_to_proba(
            self.emb_centered_ridge_.decision_function(dense_group_center(E_emb, groups)),
            self.n_classes,
        )
        return (0.15 * p1 + 0.30 * p2 + 0.15 * p3 + 0.40 * p4).astype(np.float32)
