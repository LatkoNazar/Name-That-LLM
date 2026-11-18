"""Self-Normalizing Distributional Feature Engine for Name-That-LLM.

Extracts non-content probability distribution signatures:
1. Intrinsic Multi-Tokenizer Distributions (tiktoken o200k_base, SentencePiece, Qwen BPE):
   - BPE/SPM Rank (Token ID) quantiles & rank bucket histograms
   - Token byte/char length quantiles, histograms, and Shannon length entropy
   - First-half vs second-half trajectory drift & bigram burstiness
2. Multi-Tokenizer Markov Unigram & Structural Bigram Log-Likelihood Ratio (LLR) Distributions:
   - Learned from 226,191 Open Pool passages across all 18 models
   - Evaluates per-token unigram LLR quantiles and 401x401 structural bigram transition LLR quantiles
3. Dual-Spectrometer Self-Normalizing Causal LM Distributions (Qwen2.5-0.5B & GPT-2):
   - Fast-DetectGPT analytic curvature: fdg = sum(lp + H) / sqrt(sum(Var))
   - GLTR token rank histograms (top1, top5, top20, rank>=100, logrank_mean)
   - Pointwise Mutual Information (PMI) topic-cancelled trajectory: pmi_t = lp_t - log P_uni(w_t)
   - Split-Stream Structural (function words + punctuation) vs Content token distributions
   - Cross-Model Differential (Qwen2.5-0.5B minus GPT-2)
4. Two-Way Gaussian Prompt-vs-Model Decomposition (gauss.py WPCA + Ledoit-Wolf + EM repulsion).
"""

import time
import re
from pathlib import Path
from collections import Counter
import itertools
import numpy as np
import pandas as pd
import scipy.sparse as sp
import tiktoken
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.labels import LABELS, LABEL_TO_ID, ID_TO_LABEL, FAMILY_MEMBERS

FUNCTION_WORDS = set(
    "a an the and or but if while although because as so than that which who whom whose "
    "this these those it its they them their theirs he him his she her hers we us our ours "
    "you your yours i me my mine in on at to from with without for of by over under between "
    "through into about is are was were be been being have has had do does did can could "
    "will would shall should may might must not no nor all any some each every both either "
    "neither other another such only also just very too more most less least here there "
    "when where why how what whether then now still yet even much many few little".split()
)


# ============================================================================
# 1. INTRINSIC TOKENIZER DISTRIBUTIONS
# ============================================================================
def _extract_single_tokenizer_stats(token_id_lists, token_len_lists, n_chars_arr, vocab_scale=200000):
    rows = []
    q_levels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

    for toks, tok_lens, n_chars in zip(token_id_lists, token_len_lists, n_chars_arr):
        if not len(toks):
            toks = [0]
            tok_lens = [1.0]
        arr = np.asarray(toks, dtype=np.float64)
        tl = np.asarray(tok_lens, dtype=np.float64)
        n_tok = len(arr)

        log_ids = np.log1p(np.maximum(arr, 0))
        id_q = np.quantile(log_ids, q_levels)
        id_mean = log_ids.mean()
        id_std = log_ids.std()

        # Scaled rank buckets
        s = vocab_scale / 200000.0
        b0 = (arr < 256 * s).mean()
        b1 = ((arr >= 256 * s) & (arr < 2000 * s)).mean()
        b2 = ((arr >= 2000 * s) & (arr < 10000 * s)).mean()
        b3 = ((arr >= 10000 * s) & (arr < 50000 * s)).mean()
        b4 = ((arr >= 50000 * s) & (arr < 100000 * s)).mean()
        b5 = (arr >= 100000 * s).mean()

        len_q = np.quantile(tl, q_levels)
        len_mean = tl.mean()
        len_std = tl.std()
        len_max = tl.max()

        len_hist = [(tl == k).mean() for k in range(1, 9)] + [(tl >= 9).mean()]
        p_len = np.array([x for x in len_hist if x > 0])
        len_entropy = float(-(p_len * np.log(p_len)).sum())

        half = max(n_tok // 2, 1)
        id_drift = log_ids[:half].mean() - (log_ids[half:].mean() if n_tok > half else log_ids.mean())
        len_drift = tl[:half].mean() - (tl[half:].mean() if n_tok > half else tl.mean())

        uniq_ratio = len(set(toks)) / n_tok
        bigrams = list(zip(toks[:-1], toks[1:]))
        uniq_bi_ratio = len(set(bigrams)) / max(len(bigrams), 1)

        row = np.r_[
            n_tok, n_chars / n_tok, id_mean, id_std, id_q,
            b0, b1, b2, b3, b4, b5,
            len_mean, len_std, len_max, len_q, len_hist, len_entropy,
            id_drift, len_drift, uniq_ratio, uniq_bi_ratio,
        ]
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def extract_multi_tokenizer_intrinsic_distributions(texts):
    """Extract 35 x 3 = 105 intrinsic distributional features across:
    1. OpenAI tiktoken (o200k_base)
    2. SentencePiece (microsoft/deberta-v3-small)
    3. Qwen BPE (Qwen/Qwen2.5-0.5B)
    """
    texts_str = [str(t) for t in texts]
    n_chars_arr = np.array([max(len(t), 1) for t in texts_str], dtype=np.float64)

    # 1. Tiktoken o200k_base
    enc_tik = tiktoken.get_encoding("o200k_base")
    tik_ids = [enc_tik.encode(t) for t in texts_str]
    len_cache_tik = {}
    def get_tik_len(tid):
        if tid not in len_cache_tik:
            len_cache_tik[tid] = len(enc_tik.decode_single_token_bytes(int(tid)))
        return len_cache_tik[tid]
    tik_lens = [[get_tik_len(x) for x in seq] for seq in tik_ids]
    X_tik = _extract_single_tokenizer_stats(tik_ids, tik_lens, n_chars_arr, vocab_scale=200000)

    # 2. SentencePiece (DeBERTa-v3)
    tok_spm = AutoTokenizer.from_pretrained("microsoft/deberta-v3-small")
    spm_ids = tok_spm(texts_str, add_special_tokens=False)["input_ids"]
    spm_vocab = tok_spm.get_vocab()
    id_to_spm_len = {v: len(k.replace("▁", "")) or 1 for k, v in spm_vocab.items()}
    spm_lens = [[id_to_spm_len.get(x, 3) for x in seq] for seq in spm_ids]
    X_spm = _extract_single_tokenizer_stats(spm_ids, spm_lens, n_chars_arr, vocab_scale=128000)

    # 3. Qwen BPE
    tok_qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    qwen_ids = tok_qwen(texts_str, add_special_tokens=False)["input_ids"]
    qwen_vocab = tok_qwen.get_vocab()
    id_to_qwen_len = {v: len(k.replace("Ġ", "")) or 1 for k, v in qwen_vocab.items()}
    qwen_lens = [[id_to_qwen_len.get(x, 3) for x in seq] for seq in qwen_ids]
    X_qwen = _extract_single_tokenizer_stats(qwen_ids, qwen_lens, n_chars_arr, vocab_scale=152000)

    return np.hstack([X_tik, X_spm, X_qwen])


# ============================================================================
# 2. 18-CLASS MARKOV UNIGRAM & BIGRAM LLR SCORER ON 226K OPEN POOL
# ============================================================================
class MultiClassMarkovScorer:
    """Fits 18-class Unigram (V=6001) and Structural Bigram (V=351x351) transition
    distributions on the 226,191 Open Pool corpus in a given tokenizer space.
    Outputs 16 features per target class (288 features for all 18 classes).
    """

    def __init__(self, top_k_uni=6000, top_k_bi=350, alpha=1.0):
        self.top_k_uni = top_k_uni
        self.top_k_bi = top_k_bi
        self.alpha = alpha
        self.enc = tiktoken.get_encoding("o200k_base")

    def fit(self, pool_texts, pool_models):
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
            u_seq = [self.uni_to_idx.get(x, self.uni_other) for x in seq]
            for u in u_seq:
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

        # Also compute family-centered LLR baselines so sibling models compare against their OWN family mean!
        self.family_mean_uni_logp = np.zeros_like(self.uni_logp)
        self.family_mean_bi_logp = np.zeros_like(self.bi_logp)
        for fam, members in FAMILY_MEMBERS.items():
            f_ids = [LABEL_TO_ID[m] for m in members]
            f_uni_mean = self.uni_logp[f_ids].mean(axis=0)
            f_bi_mean = self.bi_logp[f_ids].mean(axis=0)
            for idx in f_ids:
                self.family_mean_uni_logp[idx] = f_uni_mean
                self.family_mean_bi_logp[idx] = f_bi_mean

        print(f"  18-Class Markov Scorer fitted on {len(pool_texts)} texts in {time.time()-t0:.1f}s.")
        return self

    def transform(self, texts):
        q_levels = [0.10, 0.25, 0.50, 0.75, 0.90]
        rows = []
        K = len(LABELS)
        for t in texts:
            seq = self.enc.encode(str(t))
            u_seq = [self.uni_to_idx.get(x, self.uni_other) for x in seq if x in self.uni_to_idx]
            if not u_seq:
                u_seq = [self.uni_other]
            u_arr = np.asarray(u_seq, dtype=np.int64)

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
                # Global LLR
                llr_u = self.uni_logp[m_id, u_arr] - self.mean_uni_logp[u_arr]
                llr_b = self.bi_logp[m_id, b_prev, b_next] - self.mean_bi_logp[b_prev, b_next]
                # Within-Family Sibling LLR!
                f_llr_u = self.uni_logp[m_id, u_arr] - self.family_mean_uni_logp[m_id, u_arr]
                f_llr_b = self.bi_logp[m_id, b_prev, b_next] - self.family_mean_bi_logp[m_id, b_prev, b_next]

                feat.extend([
                    llr_u.mean(), llr_u.std(), (llr_u > 0).mean(), *np.quantile(llr_u, q_levels),
                    llr_b.mean(), llr_b.std(), (llr_b > 0).mean(), *np.quantile(llr_b, q_levels),
                    f_llr_u.mean(), f_llr_u.std(), (f_llr_u > 0).mean(),
                    f_llr_b.mean(), f_llr_b.std(), (f_llr_b > 0).mean(),
                ])
            rows.append(feat)
        return np.asarray(rows, dtype=np.float64)


# ============================================================================
# 3. DUAL-SPECTROMETER SELF-NORMALIZING CAUSAL LM DISTRIBUTIONS
# ============================================================================
def _is_structural_token(tok_str: str) -> bool:
    s = tok_str.strip().lower()
    if not s:
        return True
    if not any(c.isalnum() for c in s):
        return True
    return s in FUNCTION_WORDS


def _summarize_stream(lp, h, var, rank, q_levels=(0.10, 0.25, 0.50, 0.75, 0.90)):
    n = len(lp)
    if n == 0:
        return np.zeros(14, dtype=np.float64)
    q_lp = np.quantile(lp, q_levels)
    fdg = (lp + h).sum() / np.sqrt(var.sum())
    z = (lp + h) / np.sqrt(var)
    return np.array([
        lp.mean(), lp.std(), *q_lp,
        h.mean(), h.std(),
        fdg, z.mean(),
        np.log1p(rank).mean(),
        (rank == 0).mean(),
        (rank >= 100).mean(),
    ], dtype=np.float64)


@torch.no_grad()
def extract_self_normalizing_lm_distributions(
    texts,
    pool_texts_sample,
    model_name="Qwen/Qwen2.5-0.5B",
    batch_size=4,
    device="cuda",
):
    print(f"Extracting Self-Normalizing Distributions via {model_name} on {device}...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    vocab_size = max(tok.vocab_size, len(tok)) + 512
    uni_counts = np.ones(vocab_size, dtype=np.float64)
    for t in pool_texts_sample:
        ids = tok.encode(str(t), add_special_tokens=False)
        for idx in ids:
            if idx < vocab_size:
                uni_counts[idx] += 1.0
    uni_logp_table = np.log(uni_counts / uni_counts.sum())

    struct_cache = {}
    def get_is_struct(tid: int) -> bool:
        if tid not in struct_cache:
            struct_cache[tid] = _is_structural_token(tok.decode([tid]))
        return struct_cache[tid]

    lm = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    ).to(device).eval()

    all_features = []
    q_levels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90]

    for start in range(0, len(texts), batch_size):
        batch_texts = [str(t) for t in texts[start : start + batch_size]]
        enc = tok(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=320,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        att_mask = enc["attention_mask"].to(device)

        logits_bf16 = lm(input_ids=input_ids, attention_mask=att_mask).logits

        for i, text_str in enumerate(batch_texts):
            valid_mask = att_mask[i, 1:].bool()
            n = int(valid_mask.sum().item())
            n_chars = max(len(text_str), 1)
            if n == 0:
                all_features.append(np.zeros(78, dtype=np.float64))
                continue

            seq_logits = logits_bf16[i, :-1, :][valid_mask].float()
            seq_targets = input_ids[i, 1:][valid_mask]

            log_probs = torch.log_softmax(seq_logits, dim=-1)
            probs = torch.exp(log_probs)

            true_lp = log_probs.gather(-1, seq_targets.unsqueeze(-1)).squeeze(-1)
            ent = -(probs * log_probs).sum(dim=-1)
            m2 = (probs * (log_probs ** 2)).sum(dim=-1)
            ranks = (log_probs > true_lp.unsqueeze(-1)).sum(dim=-1)

            lp = true_lp.cpu().numpy().astype(np.float64)
            h = ent.cpu().numpy().astype(np.float64)
            m2_i = m2.cpu().numpy().astype(np.float64)
            rank = ranks.cpu().numpy().astype(np.float64)
            tids = seq_targets.cpu().numpy().astype(np.int64)

            var = np.maximum(m2_i - h * h, 1e-9)
            half = max(n // 2, 1)
            q_lp = np.quantile(lp, q_levels)
            q_ent = np.quantile(h, [0.10, 0.50, 0.90])

            fdg = (lp + h).sum() / np.sqrt(var.sum())
            surprise_mean = (-lp - h).mean()
            z_scores = (lp + h) / np.sqrt(var)

            base_27 = np.array([
                n, lp.mean(), lp.std(), *q_lp, lp.min(),
                h.mean(), h.std(), *q_ent,
                fdg, surprise_mean, z_scores.mean(), z_scores.std(),
                np.log1p(rank).mean(),
                (rank == 0).mean(), (rank < 5).mean(), (rank < 20).mean(), (rank >= 100).mean(),
                lp[:half].mean(), lp[half:].mean() if n > half else lp.mean(),
                -lp.sum() / n_chars / np.log(2),
            ], dtype=np.float64)

            uni_lp = np.array([uni_logp_table[min(x, vocab_size - 1)] for x in tids], dtype=np.float64)
            pmi = lp - uni_lp
            q_pmi = np.quantile(pmi, [0.10, 0.25, 0.50, 0.75, 0.90])
            pmi_fdg = (pmi + h).sum() / np.sqrt(var.sum())
            pmi_9 = np.array([
                pmi.mean(), pmi.std(), *q_pmi, pmi_fdg, (pmi > 0).mean()
            ], dtype=np.float64)

            is_struct = np.array([get_is_struct(int(x)) for x in tids], dtype=bool)
            is_cont = ~is_struct

            s_stats = _summarize_stream(lp[is_struct], h[is_struct], var[is_struct], rank[is_struct])
            c_stats = _summarize_stream(lp[is_cont], h[is_cont], var[is_cont], rank[is_cont])
            diff_stats = s_stats - c_stats

            row = np.r_[base_27, pmi_9, s_stats, c_stats, diff_stats]
            all_features.append(row)

    del lm
    torch.cuda.empty_cache()
    print(f"  Extracted 78 self-normalizing features from {model_name} in {time.time()-t0:.1f}s.")
    return np.vstack(all_features)


# ============================================================================
# 4. TWO-WAY GAUSSIAN PROMPT-VS-MODEL DECOMPOSITION (Port of gauss.py)
# ============================================================================
def _lse(A, axis=None, keepdims=False):
    m = np.max(A, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = np.log(np.sum(np.exp(A - m), axis=axis, keepdims=True)) + m
    if keepdims:
        return out
    return np.squeeze(out, axis=axis) if axis is not None else float(out.item())


def log_softmax_np(L):
    return L - _lse(L, axis=1, keepdims=True)


def fit_two_way_gaussian(X, y, prompts, n_classes=18, d_max=128, lam_floor=1e-4, sp_scale=1.0):
    """Fits Two-Way Random Effects Gaussian Model:
    Z_i = mu_c + P_p + eps_i, with Within-Prompt PCA (WPCA) and Ledoit-Wolf shrinkage.
    """
    from sklearn.covariance import ledoit_wolf_shrinkage

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    N, D = X.shape
    pu, pinv = np.unique(np.asarray(prompts), return_inverse=True)
    G = len(pu)

    mx = X.mean(0)
    sx = X.std(0)
    sx = np.where(sx > 1e-8, sx, 1.0)
    Xs = (X - mx) / sx

    # Within-Prompt PCA
    cnt_p = np.bincount(pinv, minlength=G).astype(float)
    Pm = np.zeros((G, D))
    np.add.at(Pm, pinv, Xs)
    Pm /= np.maximum(cnt_p[:, None], 1.0)
    R = Xs - Pm[pinv]

    d = int(min(d_max, max(N - G - 1, 2), D))
    _, _, Vt = np.linalg.svd(R, full_matrices=False)
    V = Vt[:d].T
    Z = Xs @ V

    # Two-way alternating mean & prompt effect estimation
    P = np.zeros((G, d))
    cls = np.unique(y)
    mu = np.zeros((n_classes, d))
    for _ in range(4):
        R_z = Z - P[pinv]
        for c in cls:
            mu[c] = R_z[y == c].mean(0)
        R_z = Z - mu[y]
        P = np.zeros_like(P)
        np.add.at(P, pinv, R_z)
        P /= np.maximum(cnt_p[:, None], 1.0)

    E = Z - mu[y] - P[pinv]
    dof = max(N - G - len(cls) + 1, 1)
    Se_raw = E.T @ E / dof
    ae = float(ledoit_wolf_shrinkage(E, assume_centered=True))
    Se = (1 - ae) * Se_raw + ae * (np.trace(Se_raw) / d) * np.eye(d)

    Pc = P - P.mean(0)
    Sp_raw = Pc.T @ Pc / max(G - 1, 1) - np.mean(1.0 / np.maximum(cnt_p, 1.0)) * Se_raw
    ap = float(ledoit_wolf_shrinkage(Pc, assume_centered=True))
    tr = max(np.trace(Sp_raw), 1e-8 * np.trace(Se))
    Sp = ((1 - ap) * Sp_raw + ap * (tr / d) * np.eye(d)) * sp_scale

    L = np.linalg.cholesky(Se + 1e-8 * np.eye(d))
    Li = np.linalg.inv(L)
    M = Li @ Sp @ Li.T
    M = 0.5 * (M + M.T)
    lam, Q = np.linalg.eigh(M)
    lam = np.clip(lam, lam_floor, None)
    A = Q.T @ Li
    W = V @ A.T

    return {
        "mx": mx,
        "sx": sx,
        "W": W,
        "m": mu @ A.T,
        "lam": lam,
    }


def score_two_way_gaussian(X, groups, prm, T=2.0, iters=5, repel=True):
    """Score test passages using Two-Way Gaussian marginal likelihoods with group centering & repulsion."""
    U = ((np.asarray(X, dtype=np.float64) - prm["mx"]) / prm["sx"]) @ prm["W"]
    m = prm["m"]
    lam = prm["lam"]
    N, _ = U.shape
    C = m.shape[0]

    # Singleton log-likelihood
    R_single = U[:, None, :] - m[None, :, :]
    L_single = -0.5 * (R_single ** 2 / (1.0 + lam)).sum(-1) / T
    out = log_softmax_np(L_single)

    if groups is None:
        return out

    _, pinv = np.unique(np.asarray(groups), return_inverse=True)
    for g in np.unique(pinv):
        idx = np.flatnonzero(pinv == g)
        n = len(idx)
        if n < 2:
            continue
        Ug = U[idx]
        v = lam / (1.0 + (n - 1) * lam)
        q = np.exp(out[idx])
        for _ in range(iters):
            s = Ug - q @ m
            tot = s.sum(0)
            p_hat = (tot - s) * v
            R_g = Ug[:, None, :] - p_hat[:, None, :] - m[None, :, :]
            Lg = -0.5 * (R_g ** 2 * (1.0 + (n - 2) * v)).sum(-1) / T
            if repel:
                qt = q.sum(0)
                Lg = Lg + np.log(np.clip(1.0 - (qt - q), 1e-4, 1.0))
            q = np.exp(log_softmax_np(Lg))
        out[idx] = np.log(np.clip(q, 1e-300, None))
    return log_softmax_np(out)


def cluster_test_prompts(texts, cap=18, thr=0.04):
    """Unsupervised agglomerative prompt clustering (capped_agglo from infer.py).
    Groups test passages that answer the same unknown prompt!
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    n = len(texts)
    if n < 2:
        return np.arange(n)
    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.10)
    Xc = vec.fit_transform([str(t) for t in texts])
    S = (Xc @ Xc.T).toarray().astype(np.float32)
    np.fill_diagonal(S, -np.inf)
    size = np.ones(n, np.int32)
    alive = np.ones(n, bool)
    lab = np.arange(n)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        M = np.where(ok, S, -np.inf)
        k = int(np.argmax(M))
        i, j = divmod(k, n)
        if not np.isfinite(M[i, j]) or M[i, j] < thr:
            break
        new = (size[i] * S[i] + size[j] * S[j]) / (size[i] + size[j])
        S[i] = new
        S[:, i] = new
        S[i, i] = -np.inf
        S[j] = -np.inf
        S[:, j] = -np.inf
        size[i] += size[j]
        alive[j] = False
        lab[lab == j] = i
    return lab


# ============================================================================
# 5. BAYESIAN DIRICHLET TYPOGRAPHIC ENCODER & POSITIONAL / MORPHOLOGICAL ANATOMY
# ============================================================================
_N_TYPO_CATS = [4, 4, 3, 3, 2, 2, 4, 2, 2]


def _extract_typo_categorical_states(texts) -> np.ndarray:
    """Extract 9 mutually exclusive categorical typographic states per passage (including final-sentence dash/comma)."""
    states = []
    for raw in texts:
        t = str(raw)
        has_sa, has_ca = ("'" in t), ("’" in t)
        s_apos = (1 if has_sa else 0) + (2 if has_ca else 0)

        if " — " in t:
            s_dash = 2
        elif "—" in t:
            s_dash = 1
        elif "–" in t:
            s_dash = 3
        else:
            s_dash = 0

        if ("“" in t) or ("”" in t):
            s_quote = 2
        elif '"' in t:
            s_quote = 1
        else:
            s_quote = 0

        n_semi = min(t.count(";"), 2)
        has_par = 1 if ("(" in t or ")" in t) else 0
        has_col = 1 if ":" in t else 0
        s_qex = (1 if "?" in t else 0) + (2 if "!" in t else 0)

        # Positional typography: does the final sentence contain an em-dash or semicolon?
        sents = [s.strip() for s in re.split(r"[.!?]+", t) if s.strip()]
        last_s = sents[-1] if sents else t
        last_has_em = 1 if ("—" in last_s or "–" in last_s) else 0
        last_has_semi = 1 if (";" in last_s or ":" in last_s) else 0

        states.append([s_apos, s_dash, s_quote, n_semi, has_par, has_col, s_qex, last_has_em, last_has_semi])
    return np.asarray(states, dtype=np.int64)


class BayesianTypoEncoder:
    """Dirichlet-smoothed Naive Bayes log-likelihood encoder over 9 categorical typographic states."""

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


_RE_WORDS = re.compile(r"[A-Za-z]+")
_RE_CONTRACTIONS = re.compile(r"\b\w+(?:n['’]t|['’]ve|['’]re|['’]ll|['’]d|['’]m)\b")
_RE_POSSESSIVE = re.compile(r"\b\w+['’]s\b|\b\w+s['’](?!\w)")
_RE_ACADEMIC_CONN = re.compile(
    r"\b(?:however|moreover|furthermore|nonetheless|nevertheless|ultimately|consequently|therefore|thus|hence|whereas|albeit)\b"
)
_RE_HEDGES = re.compile(
    r"\b(?:perhaps|might|could|would|should|although|though|while|yet|still|rather|instead|indeed)\b"
)
_RE_LATINATE = re.compile(r"\b\w+(?:tion|sion|ment|ity|ance|ence|ism|ist|ive|ous|al)\b")
_RE_OF_GENITIVE = re.compile(r"\bof\s+(?:the|a|an|this|that|these|those|its|their|our|his|her)\b")
_RE_PREP_PHRASE = re.compile(r"\b(?:in|on|at|by|with|from|into|through|across|within|under|over)\s+(?:the|a|an)\b")


def extract_morphology_and_positional_anatomy(texts) -> np.ndarray:
    """Extract 32 morphological, contraction, discourse, and Opening-Hook vs Closing-Cadence features."""
    rows = []
    for raw in texts:
        t = str(raw)
        t_low = t.lower()
        n_chars = max(len(t), 1)
        words = _RE_WORDS.findall(t_low)
        n_words = max(len(words), 1)

        # 1. Morphological & Contraction rates (per 100 words)
        n_contr = len(_RE_CONTRACTIONS.findall(t_low))
        n_poss = len(_RE_POSSESSIVE.findall(t_low))
        n_conn = len(_RE_ACADEMIC_CONN.findall(t_low))
        n_hedge = len(_RE_HEDGES.findall(t_low))
        n_lat = len(_RE_LATINATE.findall(t_low))
        n_of_gen = len(_RE_OF_GENITIVE.findall(t_low))
        n_prep = len(_RE_PREP_PHRASE.findall(t_low))

        # Synthetic ('s) vs Analytic (of the) genitive preference!
        poss_vs_of_ratio = (n_poss + 0.5) / (n_of_gen + 0.5)

        # Word length tiers (Anglo-Saxon <=4 chars vs Polysyllabic >=8 chars)
        w_lens = np.array([len(w) for w in words] if words else [4.0], dtype=np.float64)
        short_w_pct = (w_lens <= 3).mean()
        med_w_pct = ((w_lens >= 4) & (w_lens <= 7)).mean()
        long_w_pct = (w_lens >= 8).mean()
        very_long_w_pct = (w_lens >= 11).mean()
        w_len_mean = w_lens.mean()
        w_len_std = w_lens.std()

        # 2. Positional Anatomy: Opening Hook (S_1) vs Middle vs Closing Cadence (S_last)
        sents = [s.strip() for s in re.split(r"[.!?]+", t) if s.strip()]
        n_sents = max(len(sents), 1)
        sent_w_counts = np.array([max(len(_RE_WORDS.findall(s)), 1) for s in sents] if sents else [n_words], dtype=np.float64)
        mean_sent_w = sent_w_counts.mean()
        std_sent_w = sent_w_counts.std() if len(sent_w_counts) > 1 else 0.0

        first_s = sents[0] if sents else t
        last_s = sents[-1] if sents else t
        first_w = sent_w_counts[0]
        last_w = sent_w_counts[-1]

        first_to_mean_ratio = first_w / max(mean_sent_w, 1.0)
        last_to_mean_ratio = last_w / max(mean_sent_w, 1.0)
        last_to_first_ratio = last_w / max(first_w, 1.0)

        # Opening hook syntactic starter
        first_toks = _RE_WORDS.findall(first_s.lower())
        first_word = first_toks[0] if first_toks else ""
        starts_art = float(first_word in {"the", "a", "an"})
        starts_prep = float(first_word in {"in", "on", "at", "across", "throughout", "during", "under", "within", "from", "by", "with"})
        starts_subord = float(first_word in {"when", "while", "as", "although", "though", "if", "because", "once", "before", "after"})
        starts_pron = float(first_word in {"it", "we", "they", "i", "you", "he", "she", "this", "that", "there", "these"})

        # First vs Last sentence word complexity and punctuation density
        first_w_lens = np.mean([len(w) for w in first_toks]) if first_toks else w_len_mean
        last_toks = _RE_WORDS.findall(last_s.lower())
        last_w_lens = np.mean([len(w) for w in last_toks]) if last_toks else w_len_mean
        complexity_drift = last_w_lens - first_w_lens

        first_commas = first_s.count(",") / max(first_w, 1.0)
        last_commas = last_s.count(",") / max(last_w, 1.0)
        first_has_dash = float("—" in first_s or "–" in first_s)
        last_has_dash = float("—" in last_s or "–" in last_s)
        last_has_semi_col = float(";" in last_s or ":" in last_s)

        row = np.array([
            n_contr / n_words * 100,
            n_poss / n_words * 100,
            n_conn / n_words * 100,
            n_hedge / n_words * 100,
            n_lat / n_words * 100,
            n_of_gen / n_words * 100,
            n_prep / n_words * 100,
            poss_vs_of_ratio,
            short_w_pct,
            med_w_pct,
            long_w_pct,
            very_long_w_pct,
            w_len_mean,
            w_len_std,
            n_sents,
            mean_sent_w,
            std_sent_w,
            std_sent_w / max(mean_sent_w, 1.0),  # coefficient of variation of sentence rhythm
            first_w,
            last_w,
            first_to_mean_ratio,
            last_to_mean_ratio,
            last_to_first_ratio,
            starts_art,
            starts_prep,
            starts_subord,
            starts_pron,
            complexity_drift,
            first_commas,
            last_commas,
            first_has_dash,
            last_has_dash,
            last_has_semi_col,
        ], dtype=np.float64)
        rows.append(row)
    return np.vstack(rows)


# ============================================================================
# 6. MULTI-DEPTH CAUSAL LM HIDDEN STATES (LAYERS = [2, 4, 6, 8, 12, 16, 20, 24])
# ============================================================================
@torch.no_grad()
def extract_multidepth_hidden_states(
    texts,
    model_name: str = "Qwen/Qwen2.5-0.5B",
    layers=(2, 4, 6, 8, 12, 16, 20, 24),
    batch_size: int = 16,
    device: str = "cuda",
) -> dict:
    """Extract mean-pooled intermediate hidden states at specified transformer depths.

    Uses the base transformer backbone (without the 152k vocabulary LM head) so peak VRAM
    is under 0.9 GB and all 2,699 passages run in ~12 seconds on RTX 3050.
    Excludes token 0 (attention sink, mask[:, 0] = 0) and applies per-layer RMS/LayerNorm.
    """
    from transformers import AutoModel

    print(f"Extracting Multi-Depth Hidden States {layers} from {model_name} on {device}...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    backbone = AutoModel.from_pretrained(
        model_name,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    ).to(device).eval()

    layer_buffers = {l: [] for l in layers}

    for start in range(0, len(texts), batch_size):
        batch_texts = [str(t) for t in texts[start : start + batch_size]]
        enc = tok(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=320,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        att_mask = enc["attention_mask"].to(device)

        out = backbone(input_ids=input_ids, attention_mask=att_mask, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states

        # Exclude position 0 (BOS / attention sink) as in infer.py (mask[:, 0] = 0)
        mask = att_mask.unsqueeze(-1).float()
        if mask.shape[1] > 1:
            mask[:, 0, :] = 0.0
        denom = torch.clamp(mask.sum(dim=1), min=1.0)

        for l in layers:
            h_l = hs[l].float()
            pooled = (h_l * mask).sum(dim=1) / denom
            # Zero-mean unit-variance LayerNorm per sample across hidden dim
            pooled = (pooled - pooled.mean(dim=-1, keepdim=True)) / torch.clamp(pooled.std(dim=-1, keepdim=True), min=1e-6)
            layer_buffers[l].append(pooled.cpu().numpy().astype(np.float16))

    del backbone
    torch.cuda.empty_cache()
    result = {f"layer_{l}": np.vstack(layer_buffers[l]) for l in layers}
    print(f"  Extracted {len(layers)} depth layers (dim={result[f'layer_{layers[0]}'].shape[1]}) in {time.time()-t0:.1f}s.")
    return result


def cluster_prompts_by_embeddings(emb_matrix: np.ndarray, cap: int = 18, thr: float = 0.55) -> np.ndarray:
    """Unsupervised agglomerative prompt clustering using late-layer Causal LM embeddings (qwen_groups.py)."""
    E = np.asarray(emb_matrix, dtype=np.float32)
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    E_norm = E / np.maximum(norms, 1e-8)
    S = (E_norm @ E_norm.T).astype(np.float32)
    n = len(S)
    np.fill_diagonal(S, -np.inf)
    size = np.ones(n, np.int32)
    alive = np.ones(n, bool)
    lab = np.arange(n)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        M = np.where(ok, S, -np.inf)
        k = int(np.argmax(M))
        i, j = divmod(k, n)
        if not np.isfinite(M[i, j]) or M[i, j] < thr:
            break
        new = (size[i] * S[i] + size[j] * S[j]) / (size[i] + size[j])
        S[i] = new
        S[:, i] = new
        S[i, i] = -np.inf
        S[j] = -np.inf
        S[:, j] = -np.inf
        size[i] += size[j]
        alive[j] = False
        lab[lab == j] = i
    return lab
