"""RAM-safe 6-Native-BPE Open Pool + Train sparse classifier (SVC, calibrated NB, targeted specialists)."""

import contextlib
import gc
import io
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from transformers import AutoTokenizer

from src.labels import LABEL_TO_ID
from src.models.ensemble.multimodal_blend import CONFUSION_GROUP_SPECS

NATIVE_TOKENIZERS: Tuple[Tuple[str, str], ...] = (
    ("claude", "Xenova/claude-tokenizer"),
    ("glm", "zai-org/GLM-5.3-Flash"),
    ("openai", "openai/gpt-oss-20b"),
    ("gemma", "google/gemma-4-E2B-it"),
    ("qwen", "Qwen/Qwen3.8-27B"),
    ("kimi", "moonshotai/Kimi-K3"),
)

GROUP_NATIVE_TOKENIZERS: Dict[str, Tuple[str, ...]] = {
    "fable_glm3": ("claude", "glm"),
    "gpt56_3": ("openai",),
    "gemini_flash3": ("gemma",),
    "kimi_gpt55": ("kimi", "openai"),
    "claude_mid3": ("claude",),
}


def encode_bpe_tokens(texts: Sequence[str], tokenizer_name: str, local_files_only: bool = True) -> List[str]:
    """Encode texts into space-separated native BPE token ID strings quietly."""
    tok = AutoTokenizer.from_pretrained(
        tokenizer_name, local_files_only=local_files_only, trust_remote_code=True
    )
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        encoded = [" ".join(str(i) for i in tok.encode(str(t), add_special_tokens=False)) for t in texts]
    del tok
    gc.collect()
    return encoded


class NativeBPEOpenPoolModel:
    """Runs 1-2 gram TF-IDF SVC and calibrated MultinomialNB sequentially across native provider BPEs."""

    def __init__(
        self,
        tokenizers: Sequence[Tuple[str, str]] = NATIVE_TOKENIZERS,
        max_features: int = 60000,
        nb_temperature: float = 18.0,
        train_weight: float = 4.0,
        spec_train_weight: float = 5.0,
        random_state: int = 42,
    ):
        self.tokenizers = tuple(tokenizers)
        self.max_features = max_features
        self.nb_temperature = nb_temperature
        self.train_weight = train_weight
        self.spec_train_weight = spec_train_weight
        self.random_state = random_state

    def fit_predict_oof(
        self,
        op_texts: Sequence[str],
        op_y: np.ndarray,
        texts: Sequence[str],
        y_all: np.ndarray,
        splits: Sequence[Tuple[np.ndarray, np.ndarray]],
        local_files_only: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """Compute leak-free 5-fold OOF predictions one tokenizer at a time to bound peak RAM."""
        n_rows = len(texts)
        svc_sum = np.zeros((n_rows, 18), dtype=np.float64)
        nb_sum = np.zeros((n_rows, 18), dtype=np.float64)
        spec_sums = {name: np.zeros((n_rows, len(m)), dtype=np.float64) for name, m in CONFUSION_GROUP_SPECS}
        spec_counts = {name: 0 for name, _ in CONFUSION_GROUP_SPECS}
        n_ok = 0

        for tkey, tname in self.tokenizers:
            op_s = encode_bpe_tokens(op_texts, tname, local_files_only=local_files_only)
            tr_s = encode_bpe_tokens(texts, tname, local_files_only=local_files_only)

            tv = TfidfVectorizer(
                ngram_range=(1, 2), sublinear_tf=True, min_df=5, max_features=self.max_features, dtype=np.float32
            )
            X_op_t = tv.fit_transform(op_s)
            X_tr_t = tv.transform(tr_s)
            del tv
            gc.collect()

            oof_svc = np.zeros((n_rows, 18), dtype=np.float32)
            for tr_idx, val_idx in splits:
                Xf = sp.vstack([X_op_t, X_tr_t[tr_idx]], format="csr")
                yf = np.concatenate([op_y, y_all[tr_idx]])
                sw = np.concatenate(
                    [np.ones(len(op_y), dtype=np.float32), np.full(len(tr_idx), self.train_weight, dtype=np.float32)]
                )
                svc = LinearSVC(C=0.25, dual=True, class_weight="balanced", random_state=self.random_state).fit(
                    Xf, yf, sample_weight=sw
                )
                oof_svc[val_idx] = log_softmax(svc.decision_function(X_tr_t[val_idx]) * 1.8, axis=1)
                del Xf, svc
                gc.collect()

            for sname, members in CONFUSION_GROUP_SPECS:
                if tkey not in GROUP_NATIVE_TOKENIZERS.get(sname, ()):
                    continue
                ids = [LABEL_TO_ID[m] for m in members]
                k_c = len(ids)
                m2i = {cid: i for i, cid in enumerate(ids)}
                op_m = np.isin(op_y, ids)
                y_op_s = np.array([m2i[int(c)] for c in op_y[op_m]], dtype=np.int64)
                X_op_s = X_op_t[op_m]
                oof_sp = np.zeros((n_rows, k_c), dtype=np.float32)
                for tr_idx, val_idx in splits:
                    tr_m = np.isin(y_all[tr_idx], ids)
                    y_tr_s = np.array([m2i[int(c)] for c in y_all[tr_idx][tr_m]], dtype=np.int64)
                    Xf = sp.vstack([X_op_s, X_tr_t[tr_idx][tr_m]], format="csr")
                    yf = np.concatenate([y_op_s, y_tr_s])
                    sw = np.concatenate(
                        [
                            np.ones(len(y_op_s), dtype=np.float32),
                            np.full(len(y_tr_s), self.spec_train_weight, dtype=np.float32),
                        ]
                    )
                    lr = LogisticRegression(
                        C=0.4, max_iter=300, solver="lbfgs", class_weight="balanced", random_state=self.random_state
                    ).fit(Xf, yf, sample_weight=sw)
                    svc = LinearSVC(C=0.2, dual=True, class_weight="balanced", random_state=self.random_state).fit(
                        Xf, yf, sample_weight=sw
                    )
                    p_lr = lr.predict_proba(X_tr_t[val_idx])
                    df_o = svc.decision_function(X_tr_t[val_idx])
                    p_sv = (
                        softmax(np.column_stack([-df_o, df_o]) * 1.5, axis=1)
                        if k_c == 2
                        else softmax(df_o * 1.5, axis=1)
                    )
                    oof_sp[val_idx] = 0.55 * p_lr + 0.45 * p_sv
                    del Xf, lr, svc
                    gc.collect()
                spec_sums[sname] += oof_sp
                spec_counts[sname] += 1

            del X_op_t, X_tr_t
            gc.collect()

            cv = CountVectorizer(ngram_range=(1, 2), min_df=5, max_features=self.max_features, dtype=np.int32)
            X_op_c = cv.fit_transform(op_s)
            X_tr_c = cv.transform(tr_s)
            del cv, op_s, tr_s
            gc.collect()

            oof_nb = np.zeros((n_rows, 18), dtype=np.float32)
            for tr_idx, val_idx in splits:
                Xf = sp.vstack([X_op_c, X_tr_c[tr_idx]], format="csr")
                yf = np.concatenate([op_y, y_all[tr_idx]])
                sw = np.concatenate(
                    [np.ones(len(op_y), dtype=np.float32), np.full(len(tr_idx), self.train_weight, dtype=np.float32)]
                )
                oof_nb[val_idx] = MultinomialNB(alpha=0.25).fit(Xf, yf, sample_weight=sw).predict_log_proba(
                    X_tr_c[val_idx]
                )
                del Xf
                gc.collect()

            del X_op_c, X_tr_c
            gc.collect()

            svc_sum += oof_svc
            nb_sum += oof_nb
            n_ok += 1

        bpe_svc = (svc_sum / max(n_ok, 1)).astype(np.float32)
        bpe_nb_cal = log_softmax((nb_sum / max(n_ok, 1)) / self.nb_temperature, axis=1).astype(np.float32)
        bpe_specs = {
            name: (spec_sums[name] / max(spec_counts[name], 1)).astype(np.float32)
            for name in spec_sums
            if spec_counts[name] > 0
        }
        return bpe_svc, bpe_nb_cal, bpe_specs
