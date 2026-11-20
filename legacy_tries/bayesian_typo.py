"""Dirichlet-smoothed Naive Bayes encoder over categorical typographic states."""

import re

import numpy as np

from src.models.two_way_gaussian import log_softmax_np

_N_TYPO_CATS = (4, 4, 3, 3, 2, 2, 4, 2, 2)


def _extract_typo_categorical_states(texts) -> np.ndarray:
    """Extract 9 mutually exclusive categorical typographic states per passage."""
    states = []
    for raw in texts:
        t = str(raw)
        s_apos = (1 if "'" in t else 0) + (2 if "\u2019" in t else 0)

        if " \u2014 " in t:
            s_dash = 2
        elif "\u2014" in t:
            s_dash = 1
        elif "\u2013" in t:
            s_dash = 3
        else:
            s_dash = 0

        if ("\u201c" in t) or ("\u201d" in t):
            s_quote = 2
        elif '"' in t:
            s_quote = 1
        else:
            s_quote = 0

        n_semi = min(t.count(";"), 2)
        has_par = 1 if ("(" in t or ")" in t) else 0
        has_col = 1 if ":" in t else 0
        s_qex = (1 if "?" in t else 0) + (2 if "!" in t else 0)

        sents = [s.strip() for s in re.split(r"[.!?]+", t) if s.strip()]
        last_s = sents[-1] if sents else t
        last_has_em = 1 if ("\u2014" in last_s or "\u2013" in last_s) else 0
        last_has_semi = 1 if (";" in last_s or ":" in last_s) else 0

        states.append([s_apos, s_dash, s_quote, n_semi, has_par, has_col, s_qex, last_has_em, last_has_semi])
    return np.asarray(states, dtype=np.int64)


class BayesianTypoEncoder:
    """Dirichlet-smoothed Naive Bayes log-likelihood encoder over 9 typographic states."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.n_classes = 18
        self.log_liks = []

    def fit(self, texts, y: np.ndarray, n_classes: int = 18) -> "BayesianTypoEncoder":
        S = _extract_typo_categorical_states(texts) if not isinstance(texts, np.ndarray) or texts.ndim == 1 else texts
        self.n_classes = n_classes
        self.log_liks = []
        for col_idx, K_v in enumerate(_N_TYPO_CATS):
            counts = np.full((n_classes, K_v), self.alpha, dtype=np.float64)
            for c in range(n_classes):
                vals = S[y == c, col_idx]
                for v in range(K_v):
                    counts[c, v] += np.sum(vals == v)
            probs = counts / counts.sum(axis=1, keepdims=True)
            self.log_liks.append(np.log(probs))
        return self

    def transform_log_likelihood(self, texts) -> np.ndarray:
        S = _extract_typo_categorical_states(texts) if not isinstance(texts, np.ndarray) or texts.ndim == 1 else texts
        ll = np.zeros((len(S), self.n_classes), dtype=np.float64)
        for col_idx, table in enumerate(self.log_liks):
            ll += table[:, S[:, col_idx]].T
        return log_softmax_np(ll)
