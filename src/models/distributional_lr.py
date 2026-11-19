"""Distributional & pragmatic LogisticRegression and Two-Way Gaussian classifier."""

from typing import Any, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.features.centering import dense_group_center
from src.models.two_way_gaussian import fit_two_way_gaussian, score_two_way_gaussian


class DistributionalModel:
    """Fits raw LR, prompt-centered LR, and Two-Way Gaussian on dense distributional features."""

    def __init__(
        self,
        c_value: float = 0.05,
        n_classes: int = 18,
        d_max: int = 96,
        max_iter: int = 500,
        random_state: int = 42,
    ):
        self.c_value = c_value
        self.n_classes = n_classes
        self.d_max = d_max
        self.max_iter = max_iter
        self.random_state = random_state
        self.raw_scaler_: Optional[StandardScaler] = None
        self.centered_scaler_: Optional[StandardScaler] = None
        self.raw_lr_: Optional[LogisticRegression] = None
        self.centered_lr_: Optional[LogisticRegression] = None
        self.gauss_params_: Optional[dict] = None

    def fit(self, X: np.ndarray, y: np.ndarray, groups: Sequence[Any]) -> "DistributionalModel":
        X_clean = np.nan_to_num(X).astype(np.float32)
        self.raw_scaler_ = StandardScaler()
        Xd = self.raw_scaler_.fit_transform(X_clean)
        self.raw_lr_ = LogisticRegression(
            C=self.c_value,
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(Xd, y)

        X_cat = np.hstack([X_clean, dense_group_center(X_clean, groups)])
        self.centered_scaler_ = StandardScaler()
        Xdc = self.centered_scaler_.fit_transform(np.nan_to_num(X_cat))
        self.centered_lr_ = LogisticRegression(
            C=self.c_value,
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(Xdc, y)

        self.gauss_params_ = fit_two_way_gaussian(
            Xd,
            y,
            groups,
            n_classes=self.n_classes,
            d_max=self.d_max,
        )
        return self

    def transform_centered(self, X: np.ndarray, groups: Sequence[Any]) -> np.ndarray:
        X_clean = np.nan_to_num(X).astype(np.float32)
        X_cat = np.hstack([X_clean, dense_group_center(X_clean, groups)])
        return self.centered_scaler_.transform(np.nan_to_num(X_cat))

    def predict_log_proba(
        self,
        X: np.ndarray,
        groups: Sequence[Any],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_clean = np.nan_to_num(X).astype(np.float32)
        Xd = self.raw_scaler_.transform(X_clean)
        Xdc = self.transform_centered(X_clean, groups)

        lp_raw = np.log(np.clip(self.raw_lr_.predict_proba(Xd), 1e-12, 1.0))
        lp_centered = np.log(np.clip(self.centered_lr_.predict_proba(Xdc), 1e-12, 1.0))
        lp_gauss = score_two_way_gaussian(Xd, groups, self.gauss_params_, T=2.5, iters=5, repel=True)
        return lp_raw.astype(np.float32), lp_centered.astype(np.float32), lp_gauss.astype(np.float32)
