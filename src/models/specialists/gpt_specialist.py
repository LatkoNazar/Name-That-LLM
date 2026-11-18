"""GPT / OpenAI sibling specialist module with deep stylometric & syntax forensics."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
import json
import re
import joblib
import numpy as np
import pandas as pd
from collections import Counter
import scipy.sparse as sp
from scipy.sparse import issparse
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import tiktoken

from src.models.specialists._base_provider import BaseProviderSpecialist


FUNCTION_WORDS = set([
    'a', 'about', 'above', 'after', 'again', 'against', 'all', 'am', 'an', 'and', 'any', 'are', 'aren\'t',
    'as', 'at', 'be', 'because', 'been', 'before', 'being', 'below', 'between', 'both', 'but', 'by',
    'can', 'can\'t', 'cannot', 'could', 'couldn\'t', 'did', 'didn\'t', 'do', 'does', 'doesn\'t', 'doing',
    'don\'t', 'down', 'during', 'each', 'few', 'for', 'from', 'further', 'had', 'hadn\'t', 'has', 'hasn\'t',
    'have', 'haven\'t', 'having', 'he', 'he\'d', 'he\'ll', 'he\'s', 'her', 'here', 'here\'s', 'hers',
    'herself', 'him', 'himself', 'his', 'how', 'how\'s', 'i', 'i\'d', 'i\'ll', 'i\'m', 'i\'ve', 'if',
    'in', 'into', 'is', 'isn\'t', 'it', 'it\'s', 'its', 'itself', 'let\'s', 'me', 'more', 'most',
    'mustn\'t', 'my', 'myself', 'no', 'nor', 'not', 'of', 'off', 'on', 'once', 'only', 'or', 'other',
    'ought', 'our', 'ours', 'ourselves', 'out', 'over', 'own', 'same', 'shan\'t', 'she', 'she\'d',
    'she\'ll', 'she\'s', 'should', 'shouldn\'t', 'so', 'some', 'such', 'than', 'that', 'that\'s', 'the',
    'their', 'theirs', 'them', 'themselves', 'then', 'there', 'there\'s', 'these', 'they', 'they\'d',
    'they\'ll', 'they\'re', 'they\'ve', 'this', 'those', 'through', 'to', 'too', 'under', 'until', 'up',
    'very', 'was', 'wasn\'t', 'we', 'we\'d', 'we\'ll', 'we\'re', 'we\'ve', 'were', 'weren\'t', 'what',
    'what\'s', 'when', 'when\'s', 'where', 'where\'s', 'which', 'while', 'who', 'who\'s', 'whom', 'why',
    'why\'s', 'with', 'won\'t', 'would', 'wouldn\'t', 'you', 'you\'d', 'you\'ll', 'you\'re', 'you\'ve',
    'your', 'yours', 'yourself', 'yourselves'
])

STOPWORDS_LIST = [
    'the', 'and', 'of', 'to', 'a', 'in', 'that', 'is', 'it', 'for', 'as', 'with', 'be', 'by', 'on', 'not'
]


class GPTSpecialist(BaseProviderSpecialist):
    """Deep module specialist for OpenAI GPT frontier models.

    Targets 5 sibling models:
    - gpt-5.5
    - gpt-5.6-luna
    - gpt-5.6-sol
    - gpt-5.6-terra
    - gpt-6-astra

    Features:
    - Sentence rhythm and cadence (length, variance, TTR)
    - Stopword & function word distributions
    - Tiktoken o200k_base subword n-grams
    - Stamatatos topic-masked syntax n-grams (prevents prompt overfitting)
    - Character 3-5 n-grams
    - Calibrated Logistic + Ridge blend
    """

    provider_name: str = "gpt"
    target_models: List[str] = [
        "gpt-5.5",
        "gpt-5.6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-6-astra",
    ]

    def __init__(
        self,
        C: float = 1.2,
        max_iter: int = 1000,
        random_state: int = 42,
        use_svd: bool = True,
        svd_components: int = 32,
    ):
        super().__init__(
            C=C,
            max_iter=max_iter,
            random_state=random_state,
            use_svd=use_svd,
            svd_components=svd_components,
        )
        self.enc_ = None
        self.vec_tok_ = None
        self.vec_masked_ = None
        self.vec_char_ = None
        self.ridge_clf_ = None

    def _get_encoder(self):
        if self.enc_ is None:
            self.enc_ = tiktoken.get_encoding("o200k_base")
        return self.enc_

    def _apply_mask(self, text: str) -> str:
        tokens = re.findall(r"\b\w+\b|[^\w\s]", text.lower())
        return " ".join([tok if (tok in FUNCTION_WORDS or not tok.isalnum()) else "_TOPIC_" for tok in tokens])

    def _extract_forensics(self, texts: Sequence[str]) -> np.ndarray:
        enc = self._get_encoder()
        feats = []
        for t in texts:
            t_str = str(t)
            l = max(len(t_str), 1)
            words = t_str.lower().split()
            n_words = max(len(words), 1)
            toks = enc.encode(t_str)
            n_tok = max(len(toks), 1)
            sents = [s.strip() for s in re.split(r"[.!?]+", t_str) if len(s.strip()) > 0]
            w_per_s = [len(s.split()) for s in sents] if sents else [n_words]
            wc = Counter(words)
            row = [
                l, n_words, n_tok, l / n_tok, n_words / n_tok,
                float(np.mean(w_per_s)), float(np.std(w_per_s)) if len(w_per_s) > 1 else 0.0,
                len(set(words)) / n_words,
                t_str.count("—") / l * 100, t_str.count("–") / l * 100, t_str.count(";") / l * 100,
                t_str.count(",") / l * 100, t_str.count(".") / l * 100, t_str.count("(") / l * 100,
                t_str.count(")") / l * 100, t_str.count(":") / l * 100, t_str.count("?") / l * 100,
                t_str.count("!") / l * 100, t_str.count('"') / l * 100, t_str.count("'") / l * 100,
                t_str.count("-") / l * 100,
            ] + [wc[sw] / n_words * 100 for sw in STOPWORDS_LIST]
            feats.append(row)
        return np.array(feats, dtype=np.float32)

    def fit(self, X: Any, y: Any, **kwargs) -> "GPTSpecialist":
        """Fit GPT specialist on text inputs or feature matrix."""
        prompt_ids = kwargs.get("prompt_ids", None)
        local_y = self._prepare_y(y)
        self.classes_ = np.arange(len(self.target_models))

        if not self._is_text_input(X):
            # Fallback for purely numeric feature matrix inputs (e.g. from tests)
            return super().fit(X, y, **kwargs)

        self.is_text_mode_ = True
        if isinstance(X, pd.DataFrame):
            texts = X["text"].values
        else:
            texts = list(X)

        texts_seq = [str(t) for t in texts]
        enc = self._get_encoder()

        # 1. Stylometrics
        S = self._extract_forensics(texts_seq)
        self.scaler_ = StandardScaler()
        S_scaled = self.scaler_.fit_transform(S)

        # 2. Tiktoken subwords
        def tok_join(t):
            return " ".join([str(x) for x in enc.encode(t)])

        tok_texts = [tok_join(t) for t in texts_seq]
        self.vec_tok_ = TfidfVectorizer(ngram_range=(1, 3), max_features=12000, sublinear_tf=True)
        X_tok = self.vec_tok_.fit_transform(tok_texts)

        # 3. Masked Syntax n-grams
        masked_texts = [self._apply_mask(t) for t in texts_seq]
        self.vec_masked_ = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=8000, sublinear_tf=True)
        X_masked = self.vec_masked_.fit_transform(masked_texts)

        # 4. Character n-grams
        self.vec_char_ = TfidfVectorizer(ngram_range=(3, 5), analyzer="char", min_df=2, max_features=15000, sublinear_tf=True)
        X_char = self.vec_char_.fit_transform(texts_seq)

        X_all = sp.hstack([sp.csr_matrix(S_scaled), X_tok, X_masked, X_char]).tocsr()

        # Train Calibrated Logistic Regression
        self.clf_ = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            class_weight="balanced",
            solver="lbfgs",
            random_state=self.random_state,
        )
        self.clf_.fit(X_all, local_y)

        # Train Calibrated Ridge
        self.ridge_clf_ = RidgeClassifier(alpha=1.5, class_weight="balanced", random_state=self.random_state)
        self.ridge_clf_.fit(X_all, local_y)

        self.is_fitted_ = True
        return self

    def predict_proba(self, X: Any, **kwargs) -> np.ndarray:
        """Predict probability distributions across 5 GPT models."""
        if not self.is_fitted_:
            raise RuntimeError("GPTSpecialist must be fitted before predict_proba.")

        if not self._is_text_input(X):
            # Purely numeric input
            return super().predict_proba(X, **kwargs)

        if isinstance(X, pd.DataFrame):
            texts = X["text"].values
        else:
            texts = list(X)

        texts_seq = [str(t) for t in texts]
        enc = self._get_encoder()

        # 1. Stylometrics
        S = self._extract_forensics(texts_seq)
        S_scaled = self.scaler_.transform(S)

        # 2. Tiktoken subwords
        def tok_join(t):
            return " ".join([str(x) for x in enc.encode(t)])

        tok_texts = [tok_join(t) for t in texts_seq]
        X_tok = self.vec_tok_.transform(tok_texts)

        # 3. Masked Syntax n-grams
        masked_texts = [self._apply_mask(t) for t in texts_seq]
        X_masked = self.vec_masked_.transform(masked_texts)

        # 4. Character n-grams
        X_char = self.vec_char_.transform(texts_seq)

        X_all = sp.hstack([sp.csr_matrix(S_scaled), X_tok, X_masked, X_char]).tocsr()

        p_lr = self.clf_.predict_proba(X_all)

        # Ridge calibration
        d_rd = self.ridge_clf_.decision_function(X_all)
        exp_rd = np.exp(d_rd - np.max(d_rd, axis=1, keepdims=True))
        p_rd = exp_rd / np.sum(exp_rd, axis=1, keepdims=True)

        p_fused = 0.65 * p_lr + 0.35 * p_rd
        # Normalize
        p_fused = p_fused / np.sum(p_fused, axis=1, keepdims=True)

        # If clf_ classes did not cover all target models in small test batch
        full_probs = np.zeros((len(texts_seq), len(self.target_models)), dtype=np.float32)
        for i, c in enumerate(self.clf_.classes_):
            full_probs[:, c] = p_fused[:, i]

        row_sums = full_probs.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        return full_probs / row_sums

    def save(self, save_dir: Union[str, Path]) -> None:
        """Serialize GPTSpecialist state and models."""
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)

        meta = {
            "provider_name": self.provider_name,
            "target_models": self.target_models,
            "C": self.C,
            "max_iter": self.max_iter,
            "random_state": self.random_state,
            "use_svd": self.use_svd,
            "svd_components": self.svd_components,
            "is_fitted_": self.is_fitted_,
            "is_text_mode_": self.is_text_mode_,
        }
        with open(save_path / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

        artifacts = {
            "scaler": self.scaler_,
            "clf": self.clf_,
            "ridge_clf": self.ridge_clf_,
            "vec_tok": self.vec_tok_,
            "vec_masked": self.vec_masked_,
            "vec_char": self.vec_char_,
            "classes": self.classes_,
            "centerer": self.centerer_,
            "tfidf": self.tfidf_,
            "svd": self.svd_,
        }
        joblib.dump(artifacts, save_path / "model.joblib")

    @classmethod
    def load(cls, save_dir: Union[str, Path]) -> "GPTSpecialist":
        """Deserialize GPTSpecialist."""
        load_path = Path(save_dir)
        with open(load_path / "meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        specialist = cls(
            C=meta.get("C", 1.2),
            max_iter=meta.get("max_iter", 1000),
            random_state=meta.get("random_state", 42),
            use_svd=meta.get("use_svd", True),
            svd_components=meta.get("svd_components", 32),
        )
        specialist.is_fitted_ = meta.get("is_fitted_", False)
        specialist.is_text_mode_ = meta.get("is_text_mode_", False)

        artifacts = joblib.load(load_path / "model.joblib")
        specialist.scaler_ = artifacts.get("scaler")
        specialist.clf_ = artifacts.get("clf")
        specialist.ridge_clf_ = artifacts.get("ridge_clf")
        specialist.vec_tok_ = artifacts.get("vec_tok")
        specialist.vec_masked_ = artifacts.get("vec_masked")
        specialist.vec_char_ = artifacts.get("vec_char")
        specialist.classes_ = artifacts.get("classes")
        specialist.centerer_ = artifacts.get("centerer")
        specialist.tfidf_ = artifacts.get("tfidf")
        specialist.svd_ = artifacts.get("svd")

        return specialist
