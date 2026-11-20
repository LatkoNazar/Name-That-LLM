"""RAM-safe Open Pool + Train sparse TF-IDF classifier for 18 classes and confusion groups."""

import gc
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.labels import LABEL_TO_ID
from src.models.ensemble.multimodal_blend import CONFUSION_GROUP_SPECS


def load_clean_open_pool(
    parquet_path: str = "data/external/ntl_open_pool.parquet",
    min_style: float = 0.30,
    max_per_class: int = 3000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load top leak-free Open Pool rows per class while keeping peak RAM low."""
    meta = pq.read_table(
        parquet_path,
        columns=["model", "style_score", "n_words", "flag_near_train_prompt", "flag_train_prompt_regen"],
    ).to_pandas()
    mask = (
        (~meta["flag_near_train_prompt"])
        & (~meta["flag_train_prompt_regen"])
        & (meta["n_words"] >= 40)
        & (meta["style_score"] >= min_style)
        & (meta["model"].isin(LABEL_TO_ID))
    )
    meta = meta[mask].copy()
    meta["row_idx"] = meta.index
    keep_idx = np.sort(
        meta.sort_values("style_score", ascending=False)
        .groupby("model", sort=False)
        .head(max_per_class)["row_idx"]
        .to_numpy()
    )
    del meta
    gc.collect()

    tbl = pq.read_table(parquet_path, columns=["model", "text"])
    sub = tbl.take(keep_idx).to_pandas()
    del tbl
    gc.collect()
    return sub["text"].astype(str).to_numpy(), sub["model"].map(LABEL_TO_ID).to_numpy(dtype=np.int64)


class OpenPoolSparseModel:
    """Compact word(1,2) + char(3,5) TF-IDF fitted on leak-free Open Pool plus upweighted Train rows."""

    def __init__(
        self,
        max_word_features: int = 45000,
        max_char_features: int = 55000,
        train_weight: float = 4.0,
        spec_train_weight: float = 5.0,
        random_state: int = 42,
    ):
        self.max_word_features = max_word_features
        self.max_char_features = max_char_features
        self.train_weight = train_weight
        self.spec_train_weight = spec_train_weight
        self.random_state = random_state
        self.word_vec_: Optional[TfidfVectorizer] = None
        self.char_vec_: Optional[TfidfVectorizer] = None
        self.X_op_: Optional[sp.csr_matrix] = None
        self.y_op_: Optional[np.ndarray] = None
        self.global_svc_: Optional[LinearSVC] = None
        self.spec_models_: Dict[str, Tuple[int, LogisticRegression, LinearSVC]] = {}

    def fit_vocabulary(self, op_texts: Sequence[str], op_y: np.ndarray) -> "OpenPoolSparseModel":
        self.word_vec_ = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b\w+\b|[^\w\s]",
            lowercase=False,
            sublinear_tf=True,
            min_df=5,
            max_features=self.max_word_features,
            dtype=np.float32,
        )
        Xw = self.word_vec_.fit_transform(op_texts)
        self.char_vec_ = TfidfVectorizer(
            analyzer="char",
            ngram_range=(3, 5),
            lowercase=False,
            sublinear_tf=True,
            min_df=8,
            max_features=self.max_char_features,
            dtype=np.float32,
        )
        Xc = self.char_vec_.fit_transform(op_texts)
        self.X_op_ = sp.hstack([Xw, Xc], format="csr")
        self.y_op_ = np.asarray(op_y, dtype=np.int64)
        del Xw, Xc
        gc.collect()
        return self

    def transform_texts(self, texts: Sequence[str]) -> sp.csr_matrix:
        Xw = self.word_vec_.transform(texts)
        Xc = self.char_vec_.transform(texts)
        return sp.hstack([Xw, Xc], format="csr")

    def fit_global_classifier(self, X_tr: sp.csr_matrix, y_tr: np.ndarray) -> "OpenPoolSparseModel":
        X_fit = sp.vstack([self.X_op_, X_tr], format="csr")
        y_fit = np.concatenate([self.y_op_, y_tr])
        sw = np.concatenate(
            [
                np.ones(len(self.y_op_), dtype=np.float32),
                np.full(len(y_tr), self.train_weight, dtype=np.float32),
            ]
        )
        self.global_svc_ = LinearSVC(
            C=0.25, dual=True, class_weight="balanced", random_state=self.random_state
        ).fit(X_fit, y_fit, sample_weight=sw)
        del X_fit
        gc.collect()
        return self

    def fit_classifiers(self, X_tr: sp.csr_matrix, y_tr: np.ndarray) -> "OpenPoolSparseModel":
        self.fit_global_classifier(X_tr, y_tr)
        self.spec_models_ = {}
        for name, members in CONFUSION_GROUP_SPECS:
            ids = [LABEL_TO_ID[m] for m in members]
            k_c = len(ids)
            m2i = {cid: i for i, cid in enumerate(ids)}
            op_m = np.isin(self.y_op_, ids)
            tr_m = np.isin(y_tr, ids)
            if not op_m.any() or not tr_m.any():
                continue
            y_op_s = np.array([m2i[int(c)] for c in self.y_op_[op_m]], dtype=np.int64)
            y_tr_s = np.array([m2i[int(c)] for c in y_tr[tr_m]], dtype=np.int64)
            X_s = sp.vstack([self.X_op_[op_m], X_tr[tr_m]], format="csr")
            y_s = np.concatenate([y_op_s, y_tr_s])
            sw_s = np.concatenate(
                [
                    np.ones(len(y_op_s), dtype=np.float32),
                    np.full(len(y_tr_s), self.spec_train_weight, dtype=np.float32),
                ]
            )
            lr = LogisticRegression(
                C=0.4, max_iter=300, solver="lbfgs", class_weight="balanced", random_state=self.random_state
            ).fit(X_s, y_s, sample_weight=sw_s)
            svc = LinearSVC(
                C=0.2, dual=True, class_weight="balanced", random_state=self.random_state
            ).fit(X_s, y_s, sample_weight=sw_s)
            self.spec_models_[name] = (k_c, lr, svc)
            del X_s
            gc.collect()
        return self

    def predict_global(self, X_val: sp.csr_matrix) -> np.ndarray:
        return log_softmax(self.global_svc_.decision_function(X_val) * 1.8, axis=1).astype(np.float32)

    def predict(self, X_val: sp.csr_matrix) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        lp_global = self.predict_global(X_val)
        spec_probs: Dict[str, np.ndarray] = {}
        for name, (k_c, lr, svc) in self.spec_models_.items():
            p_lr = lr.predict_proba(X_val)
            df_out = svc.decision_function(X_val)
            p_svc = (
                softmax(np.column_stack([-df_out, df_out]) * 1.5, axis=1)
                if k_c == 2
                else softmax(df_out * 1.5, axis=1)
            )
            spec_probs[name] = (0.55 * p_lr + 0.45 * p_svc).astype(np.float32)
        return lp_global, spec_probs
