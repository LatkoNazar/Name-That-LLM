"""Backbone embedding classifier using Two-Way Gaussian WPCA and optional Ridge head."""

from typing import Any, Optional, Sequence, Tuple

import numpy as np
from scipy.special import log_softmax
from sklearn.linear_model import RidgeClassifier

from src.features.centering import dense_group_center
from src.models.two_way_gaussian import fit_two_way_gaussian, score_two_way_gaussian


class EmbeddingWPCAModel:
    """Reusable Two-Way Gaussian WPCA + Ridge wrapper for frozen or fine-tuned neural embeddings."""

    def __init__(
        self,
        n_classes: int = 18,
        d_max: int = 128,
        ridge_alpha: Optional[float] = None,
        scale: float = 1.5,
        temperature: float = 2.5,
        random_state: int = 42,
    ):
        self.n_classes = n_classes
        self.d_max = d_max
        self.ridge_alpha = ridge_alpha
        self.scale = scale
        self.temperature = temperature
        self.random_state = random_state
        self.wpca_params_: Optional[dict] = None
        self.raw_ridge_: Optional[RidgeClassifier] = None
        self.centered_ridge_: Optional[RidgeClassifier] = None

    def fit(self, X: np.ndarray, y: np.ndarray, groups: Sequence[Any]) -> "EmbeddingWPCAModel":
        arr = np.asarray(X, dtype=np.float32)
        self.wpca_params_ = fit_two_way_gaussian(
            arr,
            y,
            groups,
            n_classes=self.n_classes,
            d_max=self.d_max,
        )
        if self.ridge_alpha is not None:
            self.raw_ridge_ = RidgeClassifier(
                alpha=self.ridge_alpha,
                class_weight="balanced",
                random_state=self.random_state,
            ).fit(arr, y)
            self.centered_ridge_ = RidgeClassifier(
                alpha=self.ridge_alpha,
                class_weight="balanced",
                random_state=self.random_state,
            ).fit(dense_group_center(arr, groups), y)
        return self

    def predict_wpca(self, X: np.ndarray, groups: Optional[Sequence[Any]] = None) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if groups is None:
            return score_two_way_gaussian(arr, None, self.wpca_params_, T=self.temperature).astype(np.float32)
        return score_two_way_gaussian(
            arr,
            groups,
            self.wpca_params_,
            T=self.temperature,
            iters=5,
            repel=True,
        ).astype(np.float32)

    def predict_ridge(
        self,
        X: np.ndarray,
        groups: Sequence[Any],
    ) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(X, dtype=np.float32)
        lp_raw = log_softmax(self.raw_ridge_.decision_function(arr) * self.scale, axis=1)
        lp_centered = log_softmax(
            self.centered_ridge_.decision_function(dense_group_center(arr, groups)) * self.scale,
            axis=1,
        )
        return lp_raw.astype(np.float32), lp_centered.astype(np.float32)
