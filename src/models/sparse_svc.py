"""Multi-view sparse TF-IDF LinearSVC classifier (raw and prompt-centered)."""

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.special import log_softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from src.features.centering import sparse_group_center
from src.features.pragmatic import function_view, shape_view

VIEW_SPECS = (
    ("shape", "char", (2, 5), 25000, 0.6),
    ("func", "word", (1, 3), 25000, 0.6),
    ("char", "char", (3, 5), 35000, 1.0),
    ("word", "word", (1, 2), 25000, 0.8),
)


class MultiViewSparseSVC:
    """Fits four complementary TF-IDF views with raw and prompt-centered LinearSVC heads."""

    def __init__(self, c_value: float = 0.4, scale: float = 1.8, random_state: int = 42):
        self.c_value = c_value
        self.scale = scale
        self.random_state = random_state
        self.vectorizers_: List[Tuple[str, float, TfidfVectorizer]] = []
        self.raw_svc_: Optional[LinearSVC] = None
        self.centered_svc_: Optional[LinearSVC] = None

    @staticmethod
    def _prepare_view(texts: Sequence[str], kind: str) -> List[str]:
        if kind == "shape":
            return [shape_view(t) for t in texts]
        if kind == "func":
            return [function_view(t) for t in texts]
        return [str(t) for t in texts]

    def fit_transform_features(self, texts: Sequence[str]) -> sp.csr_matrix:
        self.vectorizers_ = []
        blocks = []
        for kind, analyzer, ngram_range, max_features, weight in VIEW_SPECS:
            kwargs = dict(
                analyzer=analyzer,
                ngram_range=ngram_range,
                lowercase=False,
                sublinear_tf=True,
                min_df=2,
                max_features=max_features,
                dtype=np.float32,
            )
            if analyzer == "word":
                kwargs["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
            vec = TfidfVectorizer(**kwargs)
            blocks.append(vec.fit_transform(self._prepare_view(texts, kind)) * weight)
            self.vectorizers_.append((kind, weight, vec))
        return sp.hstack(blocks, format="csr")

    def transform_features(self, texts: Sequence[str]) -> sp.csr_matrix:
        blocks = [
            vec.transform(self._prepare_view(texts, kind)) * weight
            for kind, weight, vec in self.vectorizers_
        ]
        return sp.hstack(blocks, format="csr")

    def fit(self, texts: Sequence[str], y: np.ndarray, groups: Sequence[Any]) -> "MultiViewSparseSVC":
        X = self.fit_transform_features(texts)
        self.raw_svc_ = LinearSVC(C=self.c_value, random_state=self.random_state).fit(X, y)
        Xc = sparse_group_center(X, groups)
        self.centered_svc_ = LinearSVC(C=self.c_value, random_state=self.random_state).fit(Xc, y)
        return self

    def predict_log_proba(
        self,
        texts: Sequence[str],
        groups: Sequence[Any],
    ) -> Tuple[np.ndarray, np.ndarray, sp.csr_matrix]:
        X = self.transform_features(texts)
        lp_raw = log_softmax(self.raw_svc_.decision_function(X) * self.scale, axis=1)
        Xc = sparse_group_center(X, groups)
        lp_centered = log_softmax(self.centered_svc_.decision_function(Xc) * self.scale, axis=1)
        return lp_raw.astype(np.float32), lp_centered.astype(np.float32), X
