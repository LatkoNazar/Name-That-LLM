"""Multi-view TF-IDF feature extraction."""

from typing import Tuple, List, Sequence
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer


class MultiViewTfidfExtractor:
    """Extracts combined word and character n-gram TF-IDF representations."""

    def __init__(
        self,
        word_ngram_range: Tuple[int, int] = (1, 2),
        word_max_features: int = 30000,
        char_ngram_range: Tuple[int, int] = (2, 5),
        char_max_features: int = 40000,
    ):
        self.word_vec = TfidfVectorizer(
            ngram_range=word_ngram_range,
            max_features=word_max_features,
            sublinear_tf=True,
            lowercase=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        self.char_vec = TfidfVectorizer(
            ngram_range=char_ngram_range,
            max_features=char_max_features,
            analyzer="char",
            sublinear_tf=True,
            lowercase=False,  # Keep case sensitive for punctuation and stylistic capitalization
        )

    def fit(self, texts: Sequence[str]) -> "MultiViewTfidfExtractor":
        self.word_vec.fit(texts)
        self.char_vec.fit(texts)
        return self

    def transform(self, texts: Sequence[str]) -> csr_matrix:
        X_w = self.word_vec.transform(texts)
        X_c = self.char_vec.transform(texts)
        return hstack([X_w, X_c], format="csr")

    def fit_transform(self, texts: Sequence[str]) -> csr_matrix:
        return self.fit(texts).transform(texts)
