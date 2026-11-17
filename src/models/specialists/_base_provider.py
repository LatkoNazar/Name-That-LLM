"""Base provider specialist implementation with stylometry and topic centering."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
import json
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD

from src.models.base import BaseSpecialist
from src.features.stylometry import extract_stylometry_matrix
from src.features.centering import PromptCenteringTransformer
from src.features.tfidf import MultiViewTfidfExtractor


class BaseProviderSpecialist(BaseSpecialist):
    """Deep module provider specialist.

    Combines 129 forensic stylometric markers, prompt mean centering residuals,
    and compact TF-IDF spectral components to distinguish sibling models within
    a single provider family.
    """

    provider_name: str = ""
    target_models: List[str] = []

    def __init__(
        self,
        C: float = 0.05,
        max_iter: int = 1000,
        random_state: int = 42,
        use_svd: bool = True,
        svd_components: int = 32,
    ):
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        self.use_svd = use_svd
        self.svd_components = svd_components

        # Fitted components
        self.is_fitted_: bool = False
        self.is_text_mode_: bool = False
        self.scaler_: Optional[StandardScaler] = None
        self.clf_: Optional[LogisticRegression] = None
        self.centerer_: Optional[PromptCenteringTransformer] = None
        self.tfidf_: Optional[MultiViewTfidfExtractor] = None
        self.svd_: Optional[TruncatedSVD] = None
        self.classes_: Optional[np.ndarray] = None

    def _is_text_input(self, X: Any) -> bool:
        """Determine if input is raw text or precomputed numeric features."""
        if issparse(X):
            return False
        if isinstance(X, pd.DataFrame):
            return "text" in X.columns
        if isinstance(X, np.ndarray) and np.issubdtype(X.dtype, np.number):
            return False
        return True

    def _extract_text_features(
        self,
        texts: Sequence[str],
        prompt_ids: Optional[Sequence[Any]] = None,
        is_training: bool = False,
    ) -> np.ndarray:
        """Extract stylometric + centered + SVD features from text sequences."""
        texts_seq = [str(t) if not isinstance(t, str) else t for t in texts]
        X_style = extract_stylometry_matrix(texts_seq)

        if is_training:
            self.centerer_ = PromptCenteringTransformer()
            if prompt_ids is not None:
                X_style_c = self.centerer_.fit_transform(X_style, prompt_ids)
            else:
                self.centerer_.fit(X_style)
                X_style_c = self.centerer_.transform(X_style)
        else:
            if self.centerer_ is None:
                self.centerer_ = PromptCenteringTransformer()
                self.centerer_.fit(X_style)
            X_style_c = self.centerer_.transform(X_style, prompt_ids)

        feats = [X_style, X_style_c]

        if self.use_svd:
            if is_training:
                self.tfidf_ = MultiViewTfidfExtractor(
                    word_max_features=5000,
                    char_max_features=10000,
                )
                X_tfidf = self.tfidf_.fit_transform(texts_seq)
                n_comp = min(self.svd_components, max(2, len(texts_seq) - 1))
                if X_tfidf.shape[1] > n_comp:
                    self.svd_ = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
                    X_svd = self.svd_.fit_transform(X_tfidf)
                    feats.append(X_svd)
                else:
                    self.svd_ = None
            else:
                if self.tfidf_ is not None and self.svd_ is not None:
                    X_tfidf = self.tfidf_.transform(texts_seq)
                    X_svd = self.svd_.transform(X_tfidf)
                    feats.append(X_svd)

        return np.hstack(feats).astype(np.float32)

    def _prepare_y(self, y: Any) -> np.ndarray:
        """Map target labels (model names or integers) to local indices [0..K-1]."""
        if isinstance(y, (pd.Series, pd.Index)):
            y_arr = y.to_numpy()
        else:
            y_arr = np.asarray(y)

        # Check if strings
        if y_arr.dtype.kind in ("U", "S", "O"):
            model_to_idx = {m: i for i, m in enumerate(self.target_models)}
            local_y = np.array([model_to_idx.get(str(label), -1) for label in y_arr], dtype=np.int64)
            if np.any(local_y < 0):
                invalid = y_arr[local_y < 0]
                raise ValueError(
                    f"Specialist '{self.provider_name}' received unexpected target labels: {set(invalid)}. "
                    f"Allowed models: {self.target_models}"
                )
            return local_y

        # If already integer indices
        y_int = y_arr.astype(np.int64)
        if np.all((y_int >= 0) & (y_int < len(self.target_models))):
            return y_int

        raise ValueError(
            f"Integer target values for '{self.provider_name}' must be within [0, {len(self.target_models)-1}]."
        )

    def fit(self, X: Any, y: Any, **kwargs) -> "BaseProviderSpecialist":
        """Fit specialist on either text inputs or dense feature matrix."""
        prompt_ids = kwargs.get("prompt_ids", None)

        if self._is_text_input(X):
            self.is_text_mode_ = True
            if isinstance(X, pd.DataFrame):
                texts = X["text"].values
                if prompt_ids is None and "prompt_id" in X.columns:
                    prompt_ids = X["prompt_id"].values
            else:
                texts = X
            X_features = self._extract_text_features(texts, prompt_ids=prompt_ids, is_training=True)
        else:
            self.is_text_mode_ = False
            if issparse(X):
                X_features = X.toarray().astype(np.float32)
            else:
                X_features = np.asarray(X, dtype=np.float32)

        local_y = self._prepare_y(y)
        self.classes_ = np.unique(local_y)

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X_features)

        self.clf_ = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            class_weight="balanced",
            solver="lbfgs",
            random_state=self.random_state,
        )
        self.clf_.fit(X_scaled, local_y)
        self.is_fitted_ = True
        return self

    def predict_proba(self, X: Any, **kwargs) -> np.ndarray:
        """Predict probabilities across target_models."""
        if not self.is_fitted_ or self.clf_ is None:
            raise RuntimeError(f"Specialist '{self.provider_name}' is not fitted yet.")

        prompt_ids = kwargs.get("prompt_ids", None)

        if self._is_text_input(X):
            if isinstance(X, pd.DataFrame):
                texts = X["text"].values
                if prompt_ids is None and "prompt_id" in X.columns:
                    prompt_ids = X["prompt_id"].values
            else:
                texts = X
            X_features = self._extract_text_features(texts, prompt_ids=prompt_ids, is_training=False)
        else:
            if issparse(X):
                X_features = X.toarray().astype(np.float32)
            else:
                X_features = np.asarray(X, dtype=np.float32)

        if self.scaler_ is not None:
            X_scaled = self.scaler_.transform(X_features)
        else:
            X_scaled = X_features

        n_samples = len(X_features)
        n_targets = len(self.target_models)
        full_probs = np.zeros((n_samples, n_targets), dtype=np.float64)

        raw_probs = self.clf_.predict_proba(X_scaled)
        # Map clf classes to target positions
        for clf_col, class_idx in enumerate(self.clf_.classes_):
            if 0 <= class_idx < n_targets:
                full_probs[:, class_idx] = raw_probs[:, clf_col]

        # Normalize probabilities per row
        row_sums = full_probs.sum(axis=1, keepdims=True)
        # If any row is all zeros (edge case), assign uniform prior across target models
        zero_mask = (row_sums.flatten() == 0)
        if np.any(zero_mask):
            full_probs[zero_mask] = 1.0 / n_targets
            row_sums[zero_mask] = 1.0

        return full_probs / row_sums

    def save(self, dir_path: Union[str, Path]) -> None:
        """Serialize specialist artifacts to directory."""
        path = Path(dir_path)
        path.mkdir(parents=True, exist_ok=True)

        meta = {
            "provider_name": self.provider_name,
            "target_models": self.target_models,
            "C": self.C,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "use_svd": self.use_svd,
            "svd_components": self.svd_components,
            "is_fitted": self.is_fitted_,
            "is_text_mode": self.is_text_mode_,
        }
        with open(path / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        artifacts = {
            "clf": self.clf_,
            "scaler": self.scaler_,
            "centerer": self.centerer_,
            "tfidf": self.tfidf_,
            "svd": self.svd_,
            "classes": self.classes_,
        }
        joblib.dump(artifacts, path / "model.joblib")

    @classmethod
    def load(cls, dir_path: Union[str, Path]) -> "BaseProviderSpecialist":
        """Deserialize specialist from directory artifacts."""
        path = Path(dir_path)
        with open(path / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        instance = cls(
            C=meta.get("C", 0.05),
            max_iter=meta.get("max_iter", 1000),
            random_state=meta.get("random_state", 42),
            use_svd=meta.get("use_svd", True),
            svd_components=meta.get("svd_components", 32),
        )
        instance.is_fitted_ = meta.get("is_fitted", True)
        instance.is_text_mode_ = meta.get("is_text_mode", False)

        artifacts = joblib.load(path / "model.joblib")
        instance.clf_ = artifacts.get("clf")
        instance.scaler_ = artifacts.get("scaler")
        instance.centerer_ = artifacts.get("centerer")
        instance.tfidf_ = artifacts.get("tfidf")
        instance.svd_ = artifacts.get("svd")
        instance.classes_ = artifacts.get("classes")

        return instance
