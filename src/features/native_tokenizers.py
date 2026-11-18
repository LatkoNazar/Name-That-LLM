"""Native Tokenizer Feature Extractor for LLM Forensics.

Extracts subword n-grams and compression ratios using provider-native tokenizers:
- OpenAI o200k_base (tiktoken)
- Qwen2.5 BPE
- DeBERTa / SentencePiece
"""

from typing import Any, List, Optional, Sequence, Union
import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
import tiktoken
from transformers import AutoTokenizer


class NativeTokenizerExtractor(BaseEstimator, TransformerMixin):
    """Multi-view extractor employing provider-native tokenizers for forensic attribution."""

    def __init__(
        self,
        max_features: int = 5000,
        include_compression_features: bool = True,
    ):
        self.max_features = max_features
        self.include_compression_features = include_compression_features

        # Initialize tokenizers
        self.enc_o200k = tiktoken.get_encoding("o200k_base")
        self.tok_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
        self.tok_deb = AutoTokenizer.from_pretrained("microsoft/deberta-v3-small")

        # Native vectorizers
        self.vec_o200k = TfidfVectorizer(
            tokenizer=self._tokenize_o200k,
            token_pattern=None,
            max_features=self.max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.vec_sp = TfidfVectorizer(
            tokenizer=self._tokenize_deb,
            token_pattern=None,
            max_features=self.max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )

        self.mean_stats_: Optional[np.ndarray] = None
        self.std_stats_: Optional[np.ndarray] = None

    def _tokenize_o200k(self, text: str) -> List[str]:
        return [str(t) for t in self.enc_o200k.encode(str(text))]

    def _tokenize_deb(self, text: str) -> List[str]:
        return [str(t) for t in self.tok_deb.encode(str(text), add_special_tokens=False)]

    def _tokenize_qwen(self, text: str) -> List[str]:
        return [str(t) for t in self.tok_qwen.encode(str(text), add_special_tokens=False)]

    def _extract_compression_stats(self, texts: Sequence[str]) -> np.ndarray:
        """Extract lightweight numerical compression statistics across tokenizers."""
        stats = []
        for t in texts:
            s_t = str(t)
            c_len = max(1, len(s_t))
            w_len = max(1, len(s_t.split()))

            t_o200k = self.enc_o200k.encode(s_t)
            t_qwen = self.tok_qwen.encode(s_t, add_special_tokens=False)
            t_deb = self.tok_deb.encode(s_t, add_special_tokens=False)

            n_o, n_q, n_d = max(1, len(t_o200k)), max(1, len(t_qwen)), max(1, len(t_deb))

            stats.append([
                c_len / n_o,
                c_len / n_q,
                c_len / n_d,
                w_len / n_o,
                w_len / n_q,
                w_len / n_d,
                (n_q - n_o) / n_o,
                (n_d - n_o) / n_o,
                (n_d - n_q) / n_q,
            ])
        return np.asarray(stats, dtype=np.float32)

    def fit(self, X: Sequence[str], y: Optional[Any] = None) -> "NativeTokenizerExtractor":
        str_texts = [str(x) for x in X]
        self.vec_o200k.fit(str_texts)
        self.vec_sp.fit(str_texts)

        if self.include_compression_features:
            comp_stats = self._extract_compression_stats(str_texts)
            self.mean_stats_ = comp_stats.mean(axis=0)
            self.std_stats_ = comp_stats.std(axis=0) + 1e-7

        return self

    def transform(self, X: Sequence[str]) -> sp.csr_matrix:
        str_texts = [str(x) for x in X]
        X_o200k = self.vec_o200k.transform(str_texts)
        X_sp = self.vec_sp.transform(str_texts)

        parts = [X_o200k, X_sp]

        if self.include_compression_features:
            comp_stats = self._extract_compression_stats(str_texts)
            if self.mean_stats_ is not None and self.std_stats_ is not None:
                norm_stats = (comp_stats - self.mean_stats_) / self.std_stats_
            else:
                norm_stats = comp_stats
            parts.append(sp.csr_matrix(norm_stats))

        return sp.hstack(parts, format="csr")
