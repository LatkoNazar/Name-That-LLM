"""Baseline classification models for Name That LLM."""

import numpy as np
from typing import Optional, Tuple
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression, RidgeClassifier
import lightgbm as lgb


class CalibratedRidgeClassifier:
    """Ridge classifier with calibrated softmax output."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.clf = RidgeClassifier(alpha=alpha, class_weight="balanced", random_state=42)

    def fit(self, X, y):
        self.clf.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        d = self.clf.decision_function(X)
        if d.ndim == 1:
            d = np.vstack([-d, d]).T
        # Temperature scaled softmax
        return softmax(d * 1.5, axis=1)

    def predict(self, X) -> np.ndarray:
        return self.clf.predict(X)


class CalibratedLogisticClassifier:
    """Multinomial Logistic Regression baseline with balanced class weights."""

    def __init__(self, C: float = 2.0, max_iter: int = 1000):
        self.C = C
        self.clf = LogisticRegression(
            C=C,
            max_iter=max_iter,
            class_weight="balanced",
            solver="lbfgs",
            random_state=42,
        )

    def fit(self, X, y):
        self.clf.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.clf.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        return self.clf.predict(X)


class LightGBMClassifierWrapper:
    """LightGBM classifier for stylometric features."""

    def __init__(self, n_estimators: int = 150, learning_rate: float = 0.05):
        self.clf = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=31,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )

    def fit(self, X, y):
        self.clf.fit(X, y)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.clf.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        return self.clf.predict(X)
