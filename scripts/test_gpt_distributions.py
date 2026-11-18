"""Self-Normalizing Distributional Authorship Attribution on the 5 OpenAI / GPT models.

Implements 3 Topic-Cancelling Mechanisms (for singleton k=1 passages without prompt grouping):
1. Pointwise Mutual Information (PMI) Self-Centering:
   pmi_t = log P_LM(w_t | w_<t) - log P_unigram(w_t)
2. Split-Stream Distributions (Structural/Function/Punctuation tokens vs Content tokens):
   Computes log-prob, entropy, Fast-DetectGPT curvature (fdg), and GLTR ranks strictly on
   topic-invariant structural tokens, plus the Structural-minus-Content contrast.
3. Dual-Spectrometer Cross-Model Differential (Qwen2.5-0.5B minus GPT-2):
   Cancels topic difficulty by subtracting GPT-2 surprisal/entropy/BPC from Qwen2.5-0.5B.
Plus Native tiktoken (o200k_base) Unigram + Bigram Markov LLR distributions from 73k Open Pool.
"""

import time
import re
from collections import Counter
import numpy as np
import pandas as pd
import scipy.sparse as sp
import tiktoken
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix

GPT_MODELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"]
MODEL_TO_ID = {m: i for i, m in enumerate(GPT_MODELS)}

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
# 1. NATIVE TIKTOKEN (o200k_base) INTRINSIC & BIGRAM MARKOV DISTRIBUTIONS
# ============================================================================
def extract_tiktoken_intrinsic_distributions(texts, enc):
    rows = []
    q_levels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]

    for t in texts:
        t_str = str(t)
        n_chars = max(len(t_str), 1)
        toks = enc.encode(t_str)
        if not toks:
            toks = [0]
        arr = np.asarray(toks, dtype=np.float64)
        n_tok = len(arr)

        log_ids = np.log1p(arr)
        id_q = np.quantile(log_ids, q_levels)
        id_mean = log_ids.mean()
        id_std = log_ids.std()

        b_ascii = (arr < 256).mean()
        b_2k = ((arr >= 256) & (arr < 2000)).mean()
        b_10k = ((arr >= 2000) & (arr < 10000)).mean()
        b_50k = ((arr >= 10000) & (arr < 50000)).mean()
        b_100k = ((arr >= 50000) & (arr < 100000)).mean()
        b_rare = (arr >= 100000).mean()

        tok_lens = np.array([len(enc.decode_single_token_bytes(int(x))) for x in toks], dtype=np.float64)
        len_q = np.quantile(tok_lens, q_levels)
        len_mean = tok_lens.mean()
        len_std = tok_lens.std()
        len_max = tok_lens.max()

        len_hist = [(tok_lens == k).mean() for k in range(1, 9)] + [(tok_lens >= 9).mean()]
        p_len = np.array([x for x in len_hist if x > 0])
        len_entropy = float(-(p_len * np.log(p_len)).sum())

        half = max(n_tok // 2, 1)
        id_drift = log_ids[:half].mean() - (log_ids[half:].mean() if n_tok > half else log_ids.mean())
        len_drift = tok_lens[:half].mean() - (tok_lens[half:].mean() if n_tok > half else tok_lens.mean())

        uniq_ratio = len(set(toks)) / n_tok
        bigrams = list(zip(toks[:-1], toks[1:]))
        uniq_bi_ratio = len(set(bigrams)) / max(len(bigrams), 1)

        row = np.r_[
            n_tok, n_chars / n_tok, id_mean, id_std, id_q,
            b_ascii, b_2k, b_10k, b_50k, b_100k, b_rare,
            len_mean, len_std, len_max, len_q, len_hist, len_entropy,
            id_drift, len_drift, uniq_ratio, uniq_bi_ratio,
        ]
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


class NativeMarkovDistributionScorer:
    """Computes Unigram + Structural Bigram Log-Likelihood Ratio (LLR) distributions
    in o200k_base token space from the 73,305 Open Pool GPT texts.
    """

    def __init__(self, enc, top_k_uni=6000, top_k_bi=400, alpha=1.0):
        self.enc = enc
        self.top_k_uni = top_k_uni
        self.top_k_bi = top_k_bi
        self.alpha = alpha

    def fit(self, pool_texts, pool_models):
        print("Fitting NativeMarkovDistributionScorer (Unigram + Bigram) on 73k Open Pool...")
        t0 = time.time()
        all_toks = [self.enc.encode(str(t)) for t in pool_texts]

        global_counts = Counter()
        for seq in all_toks:
            global_counts.update(seq)

        # Unigram structural vocab
        self.allowed_uni = {tok for tok, _ in global_counts.most_common(self.top_k_uni)}
        self.uni_to_idx = {tok: i for i, tok in enumerate(sorted(self.allowed_uni))}
        Vu = len(self.uni_to_idx) + 1
        self.uni_other = Vu - 1

        # Bigram structural vocab (top 400 function/punctuation tokens -> 401x401 transition matrix)
        self.allowed_bi = {tok for tok, _ in global_counts.most_common(self.top_k_bi)}
        self.bi_to_idx = {tok: i for i, tok in enumerate(sorted(self.allowed_bi))}
        Vb = len(self.bi_to_idx) + 1
        self.bi_other = Vb - 1

        K = len(GPT_MODELS)
        uni_counts = np.full((K, Vu), self.alpha, dtype=np.float64)
        bi_counts = np.full((K, Vb, Vb), 0.2, dtype=np.float64)

        for seq, m in zip(all_toks, pool_models):
            m_id = MODEL_TO_ID[m]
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

        # Conditional bigram log P(w_t | w_{t-1})
        self.bi_logp = np.log(bi_counts / bi_counts.sum(axis=2, keepdims=True))
        self.mean_bi_logp = self.bi_logp.mean(axis=0)
        print(f"  Markov Unigram (V={Vu}) + Bigram (V={Vb}x{Vb}) fitted in {time.time()-t0:.1f}s.")
        return self

    def transform(self, texts):
        q_levels = [0.10, 0.25, 0.50, 0.75, 0.90]
        rows = []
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
            # Only transitions involving at least one structural token
            struct_mask = (b_prev != self.bi_other) | (b_next != self.bi_other)
            if struct_mask.any():
                b_prev = b_prev[struct_mask]
                b_next = b_next[struct_mask]

            feat = []
            for m_id in range(len(GPT_MODELS)):
                llr_u = self.uni_logp[m_id, u_arr] - self.mean_uni_logp[u_arr]
                llr_b = self.bi_logp[m_id, b_prev, b_next] - self.mean_bi_logp[b_prev, b_next]
                feat.extend([
                    llr_u.mean(), llr_u.std(), (llr_u > 0).mean(), *np.quantile(llr_u, q_levels),
                    llr_b.mean(), llr_b.std(), (llr_b > 0).mean(), *np.quantile(llr_b, q_levels),
                ])
            rows.append(feat)
        return np.asarray(rows, dtype=np.float64)


# ============================================================================
# 2. SELF-NORMALIZING CAUSAL LM DISTRIBUTIONS (PMI + SPLIT-STREAM)
# ============================================================================
def _is_structural_token(tok_str: str) -> bool:
    s = tok_str.strip().lower()
    if not s:
        return True
    if not any(c.isalnum() for c in s):
        return True  # pure punctuation / symbols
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
    """Extracts:
    1. Raw Fast-DetectGPT & GLTR distributions (27 features)
    2. PMI Self-Centered distributions: pmi_t = lp_t - log P_unigram(w_t) (9 features)
    3. Split-Stream distributions:
       - Structural stream (function words & punctuation only, 14 features)
       - Content stream (topic words only, 14 features)
       - Structural minus Content contrast (14 features)
    Total: 78 features per Causal LM!
    """
    print(f"\nExtracting Self-Normalizing Distributions via {model_name} on {device}...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # Pre-classify vocabulary token IDs into Structural vs Content
    vocab_size = max(tok.vocab_size, len(tok)) + 512
    # Build unigram log-prob table from pool_texts_sample + texts
    print(f"  Estimating unigram background distribution & structural mask for {model_name}...")
    uni_counts = np.ones(vocab_size, dtype=np.float64)
    for t in pool_texts_sample:
        ids = tok.encode(str(t), add_special_tokens=False)
        for idx in ids:
            if idx < vocab_size:
                uni_counts[idx] += 1.0
    uni_logp_table = np.log(uni_counts / uni_counts.sum())

    # Cache structural boolean flag for observed tokens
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

            # 1. Base 27 features
            base_27 = np.array([
                n, lp.mean(), lp.std(), *q_lp, lp.min(),
                h.mean(), h.std(), *q_ent,
                fdg, surprise_mean, z_scores.mean(), z_scores.std(),
                np.log1p(rank).mean(),
                (rank == 0).mean(), (rank < 5).mean(), (rank < 20).mean(), (rank >= 100).mean(),
                lp[:half].mean(), lp[half:].mean() if n > half else lp.mean(),
                -lp.sum() / n_chars / np.log(2),
            ], dtype=np.float64)

            # 2. Mechanism 1: PMI Self-Centered trajectory (lp_t - log P_uni(w_t))
            uni_lp = np.array([uni_logp_table[min(x, vocab_size - 1)] for x in tids], dtype=np.float64)
            pmi = lp - uni_lp
            q_pmi = np.quantile(pmi, [0.10, 0.25, 0.50, 0.75, 0.90])
            pmi_fdg = (pmi + h).sum() / np.sqrt(var.sum())
            pmi_9 = np.array([
                pmi.mean(), pmi.std(), *q_pmi, pmi_fdg, (pmi > 0).mean()
            ], dtype=np.float64)

            # 3. Mechanism 2: Split-Stream (Structural vs Content tokens)
            is_struct = np.array([get_is_struct(int(x)) for x in tids], dtype=bool)
            is_cont = ~is_struct

            s_stats = _summarize_stream(lp[is_struct], h[is_struct], var[is_struct], rank[is_struct])
            c_stats = _summarize_stream(lp[is_cont], h[is_cont], var[is_cont], rank[is_cont])
            diff_stats = s_stats - c_stats  # Cancels passage baseline!

            row = np.r_[base_27, pmi_9, s_stats, c_stats, diff_stats]
            all_features.append(row)

    del lm
    torch.cuda.empty_cache()
    print(f"  Extracted 78 self-normalizing features from {model_name} in {time.time()-t0:.1f}s.")
    return np.vstack(all_features)


# ============================================================================
# 3. CONTENT-FREE STRUCTURAL VIEWS
# ============================================================================
def shape_view(text: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", str(text))


def function_view(text: str) -> str:
    return " ".join(
        w.lower() if w.lower() in FUNCTION_WORDS or not w.isalnum() else "CONTENT"
        for w in re.findall(r"\w+|[^\w\s]", str(text))
    )


def build_distort_fn(fit_texts, top_k=100):
    wre = re.compile(r"[A-Za-z’']+")
    cnt = Counter(w.lower() for t in fit_texts for w in wre.findall(str(t)))
    keep = {w for w, _ in cnt.most_common(top_k)}
    return lambda arr: [wre.sub(lambda m: m.group(0) if m.group(0).lower() in keep else "*", str(t)) for t in arr]


def sparse_group_centre(X, groups):
    X = sp.csr_matrix(X)
    _, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    M = sp.csr_matrix((np.ones(len(inv)), (np.arange(len(inv)), inv)), shape=(X.shape[0], len(cnt)))
    means = sp.diags(1.0 / np.maximum(cnt, 1)) @ (M.T @ X)
    return (X - M @ means).tocsr()


def dense_group_centre(X, groups):
    X = np.asarray(X, dtype=np.float64).copy()
    for g in np.unique(groups):
        mask = groups == g
        if mask.sum() >= 2:
            X[mask] -= X[mask].mean(axis=0, keepdims=True)
    return X


def main():
    df_train = pd.read_csv("data/raw/train.csv")
    df_gpt = df_train[df_train["model"].isin(GPT_MODELS)].copy().reset_index(drop=True)
    df_gpt["label"] = df_gpt["model"].map(MODEL_TO_ID)

    df_pool = pd.read_parquet("data/external/ntl_open_pool.parquet")
    df_pool_gpt = df_pool[df_pool["model"].isin(GPT_MODELS)].copy().reset_index(drop=True)
    official_texts = set(df_gpt["text"].unique())
    df_pool_gpt = df_pool_gpt[~df_pool_gpt["text"].isin(official_texts)].reset_index(drop=True)

    enc = tiktoken.get_encoding("o200k_base")

    # 1. Intrinsic tiktoken distributions
    X_tik = extract_tiktoken_intrinsic_distributions(df_gpt["text"].values, enc)

    # 2. Unigram + Bigram Markov LLR distributions from 73,305 Open Pool GPT texts
    markov = NativeMarkovDistributionScorer(enc, top_k_uni=6000, top_k_bi=400, alpha=1.0)
    markov.fit(df_pool_gpt["text"].values, df_pool_gpt["model"].values)
    X_markov = markov.transform(df_gpt["text"].values)

    # 3. Spectrometer 1: Qwen2.5-0.5B (78 features: base + PMI + Structural/Content split)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pool_sample = df_pool_gpt["text"].sample(15000, random_state=42).values
    X_qwen = extract_self_normalizing_lm_distributions(
        df_gpt["text"].values, pool_sample, model_name="Qwen/Qwen2.5-0.5B", batch_size=4, device=device
    )

    # 4. Spectrometer 2: GPT-2 (78 features: base + PMI + Structural/Content split)
    X_gpt2 = extract_self_normalizing_lm_distributions(
        df_gpt["text"].values, pool_sample, model_name="gpt2", batch_size=8, device=device
    )

    # 5. Mechanism 3: Cross-Model Differential (Qwen2.5-0.5B minus GPT-2)
    # Subtract aligned 78 distributional metrics to cancel topic difficulty!
    X_cross_diff = X_qwen - X_gpt2

    # Print Self-Normalized Signature Table
    print("\n==================== SELF-NORMALIZED DISTRIBUTION SIGNATURES ====================")
    sig_df = pd.DataFrame({
        "model": df_gpt["model"],
        "pmi_mean (Qwen)": X_qwen[:, 27],
        "struct_lp (Qwen)": X_qwen[:, 36],
        "struct_minus_content_lp": X_qwen[:, 64],
        "cross_lp (Qwen - GPT2)": X_cross_diff[:, 1],
        "cross_fdg (Qwen - GPT2)": X_cross_diff[:, 15],
        "cross_bpc (Qwen - GPT2)": X_cross_diff[:, 26],
        "markov_bi_llr_luna": X_markov[:, 16 + 8],
        "markov_bi_llr_sol": X_markov[:, 32 + 8],
    })
    print(sig_df.groupby("model").mean().to_string())

    X_dist_full = np.hstack([X_tik, X_markov, X_qwen, X_gpt2, X_cross_diff])
    X_dist_centered = dense_group_centre(X_dist_full, df_gpt["prompt_id"].values)

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

    s_dist_singleton = []
    s_comb_singleton = []
    s_dist_centered = []
    s_comb_centered = []
    oof_singleton = np.zeros(len(df_gpt), dtype=int)
    oof_centered = np.zeros(len(df_gpt), dtype=int)

    for fold, (tr_idx, val_idx) in enumerate(sgkf.split(df_gpt, df_gpt["label"], groups=df_gpt["prompt_id"])):
        y_tr, y_val = df_gpt["label"].values[tr_idx], df_gpt["label"].values[val_idx]
        tr_texts, val_texts = df_gpt["text"].values[tr_idx], df_gpt["text"].values[val_idx]
        tr_prompts, val_prompts = df_gpt["prompt_id"].values[tr_idx], df_gpt["prompt_id"].values[val_idx]

        # 1. Pure Self-Normalized Distributional Features (Singleton k=1, NO prompt grouping)
        scaler1 = StandardScaler()
        Xd_tr = scaler1.fit_transform(np.nan_to_num(X_dist_full[tr_idx]))
        Xd_val = scaler1.transform(np.nan_to_num(X_dist_full[val_idx]))
        clf_d = LogisticRegression(C=0.08, max_iter=1000, class_weight="balanced", random_state=42)
        clf_d.fit(Xd_tr, y_tr)
        p_d = clf_d.predict_proba(Xd_val)
        s_dist_singleton.append(balanced_accuracy_score(y_val, np.argmax(p_d, axis=1)))

        # 2. Content-Free Structural Projections (Singleton k=1)
        distort_fn = build_distort_fn(tr_texts, top_k=100)
        views_tr, views_val = [], []
        for name, prep, an, lo, hi, mf, wv in [
            ("shape", lambda arr: [shape_view(x) for x in arr], "char", 2, 6, 30000, 0.7),
            ("func", lambda arr: [function_view(x) for x in arr], "word", 1, 3, 25000, 0.7),
            ("distort_c", distort_fn, "char", 2, 6, 30000, 0.7),
            ("char", lambda arr: arr, "char", 3, 5, 35000, 1.0),
        ]:
            kw = dict(analyzer=an, ngram_range=(lo, hi), lowercase=False, sublinear_tf=True, min_df=2, max_features=mf)
            if an == "word":
                kw["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
            vec = TfidfVectorizer(**kw)
            views_tr.append(vec.fit_transform(prep(tr_texts)) * wv)
            views_val.append(vec.transform(prep(val_texts)) * wv)

        Xs_tr = sp.hstack(views_tr, format="csr")
        Xs_val = sp.hstack(views_val, format="csr")
        clf_s = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
        clf_s.fit(Xs_tr, y_tr)
        p_s = clf_s.predict_proba(Xs_val)

        # Singleton combined (k=1)
        p_single = 0.55 * p_d + 0.45 * p_s
        preds_single = np.argmax(p_single, axis=1)
        oof_singleton[val_idx] = preds_single
        s_comb_singleton.append(balanced_accuracy_score(y_val, preds_single))

        # 3. With Prompt-Group Centering
        scaler2 = StandardScaler()
        Xdc_tr = scaler2.fit_transform(np.nan_to_num(np.hstack([X_dist_full[tr_idx], X_dist_centered[tr_idx]])))
        Xdc_val = scaler2.transform(np.nan_to_num(np.hstack([X_dist_full[val_idx], X_dist_centered[val_idx]])))
        clf_dc = LogisticRegression(C=0.08, max_iter=1000, class_weight="balanced", random_state=42)
        clf_dc.fit(Xdc_tr, y_tr)
        p_dc = clf_dc.predict_proba(Xdc_val)
        s_dist_centered.append(balanced_accuracy_score(y_val, np.argmax(p_dc, axis=1)))

        Xsc_tr = sparse_group_centre(Xs_tr, tr_prompts)
        Xsc_val = sparse_group_centre(Xs_val, val_prompts)
        clf_sc = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
        clf_sc.fit(Xsc_tr, y_tr)
        p_sc = clf_sc.predict_proba(Xsc_val)

        p_cent = 0.25 * p_d + 0.35 * p_dc + 0.20 * p_s + 0.20 * p_sc
        preds_cent = np.argmax(p_cent, axis=1)
        oof_centered[val_idx] = preds_cent
        s_comb_centered.append(balanced_accuracy_score(y_val, preds_cent))

    print("\n==================== 5-FOLD CV RESULTS: SELF-NORMALIZED DISTRIBUTIONS ====================")
    print(f"A. Pure Distributions (Singleton k=1, NO prompt grouping):   {np.mean(s_dist_singleton)*100:.2f}% {[f'{s*100:.1f}%' for s in s_dist_singleton]}")
    print(f"B. Full Singleton Ensemble (k=1, NO prompt grouping):        {np.mean(s_comb_singleton)*100:.2f}% {[f'{s*100:.1f}%' for s in s_comb_singleton]}")
    print(f"C. Pure Distributions + Prompt-Group Centering:              {np.mean(s_dist_centered)*100:.2f}% {[f'{s*100:.1f}%' for s in s_dist_centered]}")
    print(f"D. Full Ensemble + Prompt-Group Centering:                   {np.mean(s_comb_centered)*100:.2f}% {[f'{s*100:.1f}%' for s in s_comb_centered]}")

    print("\n=== Classification Report: SINGLETON (k=1, Zero Prompt Grouping) ===")
    print(classification_report(df_gpt["label"].values, oof_singleton, target_names=GPT_MODELS))

    print("\n=== Classification Report: WITH PROMPT-GROUP CENTERING ===")
    print(classification_report(df_gpt["label"].values, oof_centered, target_names=GPT_MODELS))


if __name__ == "__main__":
    main()
