"""18-class Unigram and Structural Bigram Markov log-likelihood ratio scorer."""

from collections import Counter
import time

import numpy as np
import tiktoken

from src.labels import FAMILY_MEMBERS, LABELS, LABEL_TO_ID


class MultiClassMarkovScorer:
    """Fits 18-class unigram and bigram transition distributions in o200k_base space."""

    def __init__(self, top_k_uni: int = 6000, top_k_bi: int = 350, alpha: float = 1.0):
        self.top_k_uni = top_k_uni
        self.top_k_bi = top_k_bi
        self.alpha = alpha
        self.enc = tiktoken.get_encoding("o200k_base")

    def fit(self, pool_texts, pool_models) -> "MultiClassMarkovScorer":
        t0 = time.time()
        all_toks = [self.enc.encode(str(t)) for t in pool_texts]
        global_counts = Counter()
        for seq in all_toks:
            global_counts.update(seq)

        self.allowed_uni = {tok for tok, _ in global_counts.most_common(self.top_k_uni)}
        self.uni_to_idx = {tok: i for i, tok in enumerate(sorted(self.allowed_uni))}
        Vu = len(self.uni_to_idx) + 1
        self.uni_other = Vu - 1

        self.allowed_bi = {tok for tok, _ in global_counts.most_common(self.top_k_bi)}
        self.bi_to_idx = {tok: i for i, tok in enumerate(sorted(self.allowed_bi))}
        Vb = len(self.bi_to_idx) + 1
        self.bi_other = Vb - 1

        K = len(LABELS)
        uni_counts = np.full((K, Vu), self.alpha, dtype=np.float64)
        bi_counts = np.full((K, Vb, Vb), 0.2, dtype=np.float64)

        for seq, m in zip(all_toks, pool_models):
            if m not in LABEL_TO_ID:
                continue
            m_id = LABEL_TO_ID[m]
            for u in (self.uni_to_idx.get(x, self.uni_other) for x in seq):
                uni_counts[m_id, u] += 1.0

            b_seq = [self.bi_to_idx.get(x, self.bi_other) for x in seq]
            if len(b_seq) >= 2:
                prev_arr = np.asarray(b_seq[:-1], dtype=np.int64)
                next_arr = np.asarray(b_seq[1:], dtype=np.int64)
                np.add.at(bi_counts[m_id], (prev_arr, next_arr), 1.0)

        self.uni_logp = np.log(uni_counts / uni_counts.sum(axis=1, keepdims=True))
        self.mean_uni_logp = self.uni_logp.mean(axis=0)
        self.bi_logp = np.log(bi_counts / bi_counts.sum(axis=2, keepdims=True))
        self.mean_bi_logp = self.bi_logp.mean(axis=0)

        self.family_mean_uni_logp = np.zeros_like(self.uni_logp)
        self.family_mean_bi_logp = np.zeros_like(self.bi_logp)
        for members in FAMILY_MEMBERS.values():
            f_ids = [LABEL_TO_ID[m] for m in members]
            f_uni_mean = self.uni_logp[f_ids].mean(axis=0)
            f_bi_mean = self.bi_logp[f_ids].mean(axis=0)
            for idx in f_ids:
                self.family_mean_uni_logp[idx] = f_uni_mean
                self.family_mean_bi_logp[idx] = f_bi_mean

        print(f"  18-Class Markov Scorer fitted on {len(pool_texts)} texts in {time.time() - t0:.1f}s.")
        return self

    def transform(self, texts) -> np.ndarray:
        q_levels = [0.10, 0.25, 0.50, 0.75, 0.90]
        rows = []
        K = len(LABELS)
        for t in texts:
            seq = self.enc.encode(str(t))
            u_seq = [self.uni_to_idx.get(x, self.uni_other) for x in seq if x in self.uni_to_idx]
            u_arr = np.asarray(u_seq or [self.uni_other], dtype=np.int64)

            b_seq = [self.bi_to_idx.get(x, self.bi_other) for x in seq]
            if len(b_seq) < 2:
                b_seq = [self.bi_other, self.bi_other]
            b_prev = np.asarray(b_seq[:-1], dtype=np.int64)
            b_next = np.asarray(b_seq[1:], dtype=np.int64)
            struct_mask = (b_prev != self.bi_other) | (b_next != self.bi_other)
            if struct_mask.any():
                b_prev = b_prev[struct_mask]
                b_next = b_next[struct_mask]

            feat = []
            for m_id in range(K):
                llr_u = self.uni_logp[m_id, u_arr] - self.mean_uni_logp[u_arr]
                llr_b = self.bi_logp[m_id, b_prev, b_next] - self.mean_bi_logp[b_prev, b_next]
                f_llr_u = self.uni_logp[m_id, u_arr] - self.family_mean_uni_logp[m_id, u_arr]
                f_llr_b = self.bi_logp[m_id, b_prev, b_next] - self.family_mean_bi_logp[m_id, b_prev, b_next]
                feat.extend(
                    [
                        llr_u.mean(), llr_u.std(), (llr_u > 0).mean(), *np.quantile(llr_u, q_levels),
                        llr_b.mean(), llr_b.std(), (llr_b > 0).mean(), *np.quantile(llr_b, q_levels),
                        f_llr_u.mean(), f_llr_u.std(), (f_llr_u > 0).mean(),
                        f_llr_b.mean(), f_llr_b.std(), (f_llr_b > 0).mean(),
                    ]
                )
            rows.append(feat)
        return np.asarray(rows, dtype=np.float64)
