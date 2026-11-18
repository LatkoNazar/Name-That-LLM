"""End-to-End Evaluation of the Self-Normalizing Distributional Hierarchy across all 18 models.

1. Extracts & caches Multi-Tokenizer + Dual-Spectrometer + 226k-Open-Pool Markov LLR distributions
   for all 2,160 texts in train.csv -> artifacts/features/train_distributions.npz.
2. Evaluates Within-Family 5-Fold Prompt-Disjoint CV for:
   - OpenAI / GPT (5 models)
   - Anthropic / Claude (5 models)
   - Google / Gemini (4 models)
   - ZAI / GLM (2 models)
3. Evaluates the Full 18-Class 2-Stage Hierarchical Distributional Pipeline across all 5 Folds
   (and blends with DeBERTa on Fold 0).
"""

import os
import time
import re
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, accuracy_score, classification_report

from src.labels import LABELS, LABEL_TO_ID, ID_TO_LABEL, LAB_OF, FAMILY_MEMBERS
from src.metrics import compute_balanced_accuracy, simulate_k2_balanced_accuracy
from src.features.distributions import (
    FUNCTION_WORDS,
    extract_multi_tokenizer_intrinsic_distributions,
    MultiClassMarkovScorer,
    extract_self_normalizing_lm_distributions,
    fit_two_way_gaussian,
    score_two_way_gaussian,
    cluster_test_prompts,
)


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


def get_or_extract_distributions(df_train: pd.DataFrame, cache_path: Path) -> dict:
    if cache_path.is_file():
        print(f"Loading cached distributional features from {cache_path}...")
        data = np.load(cache_path)
        return {k: data[k] for k in data.files}

    print("Extracting full distributional feature matrix for all 2,160 train.csv texts...")
    t0 = time.time()
    texts = df_train["text"].values

    # 1. Intrinsic Multi-Tokenizer Distributions (105 features: o200k_base, SentencePiece, Qwen BPE)
    print("\n[1/4] Extracting Intrinsic Multi-Tokenizer Distributions (o200k + SentencePiece + Qwen BPE)...")
    X_intr = extract_multi_tokenizer_intrinsic_distributions(texts)

    # 2. 18-Class Markov Unigram + Bigram LLR from 226,191 Open Pool texts (396 features)
    print("\n[2/4] Fitting 18-Class Markov Unigram & Bigram LLR Scorer on 226k Open Pool...")
    df_pool = pd.read_parquet("data/external/ntl_open_pool.parquet")
    official_set = set(df_train["text"].unique())
    df_pool_clean = df_pool[~df_pool["text"].isin(official_set)].reset_index(drop=True)

    markov = MultiClassMarkovScorer(top_k_uni=6000, top_k_bi=350, alpha=1.0)
    markov.fit(df_pool_clean["text"].values, df_pool_clean["model"].values)
    X_markov = markov.transform(texts)

    # 3. Spectrometer 1: Qwen2.5-0.5B (78 features)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pool_sample = df_pool_clean["text"].sample(20000, random_state=42).values
    print("\n[3/4] Extracting Spectrometer 1 (Qwen/Qwen2.5-0.5B)...")
    X_qwen = extract_self_normalizing_lm_distributions(
        texts, pool_sample, model_name="Qwen/Qwen2.5-0.5B", batch_size=4, device=device
    )

    # 4. Spectrometer 2: GPT-2 (78 features)
    print("\n[4/4] Extracting Spectrometer 2 (gpt2)...")
    X_gpt2 = extract_self_normalizing_lm_distributions(
        texts, pool_sample, model_name="gpt2", batch_size=8, device=device
    )

    X_cross = X_qwen - X_gpt2

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        X_intr=X_intr,
        X_markov=X_markov,
        X_qwen=X_qwen,
        X_gpt2=X_gpt2,
        X_cross=X_cross,
    )
    print(f"\nCached all distributional features to {cache_path} in {time.time()-t0:.1f}s!")
    return {
        "X_intr": X_intr,
        "X_markov": X_markov,
        "X_qwen": X_qwen,
        "X_gpt2": X_gpt2,
        "X_cross": X_cross,
    }


def evaluate_family_cohort(df_train, feats, family_name, target_models):
    mask = df_train["model"].isin(target_models).values
    df_sub = df_train[mask].copy().reset_index(drop=True)
    m2i = {m: i for i, m in enumerate(target_models)}
    y_sub = df_sub["model"].map(m2i).values
    prompts_sub = df_sub["prompt_id"].values
    texts_sub = df_sub["text"].values

    # Slice Markov features corresponding to this family's models (22 features per model)
    fam_global_ids = [LABEL_TO_ID[m] for m in target_models]
    markov_cols = []
    for gid in fam_global_ids:
        markov_cols.extend(range(gid * 22, (gid + 1) * 22))

    X_dist = np.hstack([
        feats["X_intr"][mask],
        feats["X_markov"][mask][:, markov_cols],
        feats["X_qwen"][mask],
        feats["X_gpt2"][mask],
        feats["X_cross"][mask],
    ])
    X_dist_cent = dense_group_centre(X_dist, prompts_sub)

    # Print signature table for this family
    sig_df = pd.DataFrame({
        "model": df_sub["model"],
        "o200k_bpe_rank": feats["X_intr"][mask][:, 2],
        "spm_rank": feats["X_intr"][mask][:, 35 + 2],
        "qwen_pmi_mean": feats["X_qwen"][mask][:, 27],
        "struct_lp": feats["X_qwen"][mask][:, 36],
        "cross_lp(Qwen-GPT2)": feats["X_cross"][mask][:, 1],
        "cross_fdg(Qwen-GPT2)": feats["X_cross"][mask][:, 15],
        "bpc(Qwen)": feats["X_qwen"][mask][:, 26],
    })
    print(f"\n==================== {family_name.upper()} COHORT ({len(target_models)} models, Chance={100/len(target_models):.1f}%) ====================")
    print(sig_df.groupby("model").mean().to_string())

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    s_single = []
    s_cent = []
    oof_cent = np.zeros(len(df_sub), dtype=int)

    for tr_idx, val_idx in sgkf.split(df_sub, y_sub, groups=prompts_sub):
        y_tr, y_val = y_sub[tr_idx], y_sub[val_idx]
        tr_texts, val_texts = texts_sub[tr_idx], texts_sub[val_idx]
        tr_p, val_p = prompts_sub[tr_idx], prompts_sub[val_idx]

        # 1. Singleton distributions
        sc1 = StandardScaler()
        Xd_tr = sc1.fit_transform(np.nan_to_num(X_dist[tr_idx]))
        Xd_val = sc1.transform(np.nan_to_num(X_dist[val_idx]))
        clf_d = LogisticRegression(C=0.08, max_iter=1000, class_weight="balanced", random_state=42).fit(Xd_tr, y_tr)
        p_d = clf_d.predict_proba(Xd_val)

        # 2. Structural views
        distort_fn = build_distort_fn(tr_texts, top_k=100)
        v_tr, v_val = [], []
        for prep, an, lo, hi, mf, wv in [
            (lambda arr: [shape_view(x) for x in arr], "char", 2, 6, 30000, 0.7),
            (lambda arr: [function_view(x) for x in arr], "word", 1, 3, 25000, 0.7),
            (distort_fn, "char", 2, 6, 30000, 0.7),
            (lambda arr: arr, "char", 3, 5, 35000, 1.0),
        ]:
            kw = dict(analyzer=an, ngram_range=(lo, hi), lowercase=False, sublinear_tf=True, min_df=2, max_features=mf)
            if an == "word":
                kw["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
            vec = TfidfVectorizer(**kw)
            v_tr.append(vec.fit_transform(prep(tr_texts)) * wv)
            v_val.append(vec.transform(prep(val_texts)) * wv)
        Xs_tr = sp.hstack(v_tr, format="csr")
        Xs_val = sp.hstack(v_val, format="csr")
        clf_s = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42).fit(Xs_tr, y_tr)
        p_s = clf_s.predict_proba(Xs_val)

        p_single = 0.55 * p_d + 0.45 * p_s
        s_single.append(balanced_accuracy_score(y_val, np.argmax(p_single, axis=1)))

        # 3. Group-centered
        sc2 = StandardScaler()
        Xdc_tr = sc2.fit_transform(np.nan_to_num(np.hstack([X_dist[tr_idx], X_dist_cent[tr_idx]])))
        Xdc_val = sc2.transform(np.nan_to_num(np.hstack([X_dist[val_idx], X_dist_cent[val_idx]])))
        clf_dc = LogisticRegression(C=0.08, max_iter=1000, class_weight="balanced", random_state=42).fit(Xdc_tr, y_tr)
        p_dc = clf_dc.predict_proba(Xdc_val)

        Xsc_tr = sparse_group_centre(Xs_tr, tr_p)
        Xsc_val = sparse_group_centre(Xs_val, val_p)
        clf_sc = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42).fit(Xsc_tr, y_tr)
        p_sc = clf_sc.predict_proba(Xsc_val)

        # Two-Way Gaussian WPCA on distributional features
        prm_g = fit_two_way_gaussian(Xd_tr, y_tr, tr_p, n_classes=len(target_models), d_max=48)
        p_gauss = np.exp(score_two_way_gaussian(Xd_val, val_p, prm_g, T=2.5, iters=5, repel=True))

        p_cent = 0.20 * p_d + 0.30 * p_dc + 0.15 * p_s + 0.15 * p_sc + 0.20 * p_gauss
        preds_c = np.argmax(p_cent, axis=1)
        oof_cent[val_idx] = preds_c
        s_cent.append(balanced_accuracy_score(y_val, preds_c))

    print(f"\n--> {family_name.upper()} 5-Fold Singleton (k=1) BA:       {np.mean(s_single)*100:.2f}% {[f'{s*100:.1f}%' for s in s_single]}")
    print(f"--> {family_name.upper()} 5-Fold Group-Centered + Gauss BA: {np.mean(s_cent)*100:.2f}% {[f'{s*100:.1f}%' for s in s_cent]}")
    print(classification_report(y_sub, oof_cent, target_names=target_models))
    return np.mean(s_single), np.mean(s_cent)


def apply_typographic_invariants(probs: np.ndarray, texts, penalty: float = 0.03) -> np.ndarray:
    """Apply soft typographic invariants discovered in train.csv and apex_postprocess.py:
    1. ' — ' (spaced em-dash): only allowed in {claude-opus-4-6, claude-opus-5, glm-5.3, glm-5.3-flash}
    2. '’' (curly apostrophe): forbidden in claude-* and glm-* (0.0% occurrence)
    3. '“' or '”' (curly quotes): forbidden in claude-*, glm-*, gemini-3.1/3.6/3.7 (0.0% occurrence)
    4. '—' (any em-dash): forbidden in gemini-* (0.0-0.2% occurrence)
    5. '"' (straight double quote): forbidden in gpt-5.6-*, gpt-6-astra, gemini-3.7-flash, qwen3.8-max (0.0%)
    """
    out = probs.copy()
    allowed_spaced_em = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
    forbid_spaced_em = np.array([m not in allowed_spaced_em for m in LABELS])
    forbid_curly_apos = np.array([m.startswith(("claude-", "glm-")) for m in LABELS])
    forbid_curly_quote = np.array([
        m.startswith(("claude-", "glm-")) or m in {"gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash"}
        for m in LABELS
    ])
    forbid_any_em = np.array([m.startswith("gemini-") for m in LABELS])
    forbid_straight_quote = np.array([
        m in {"gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "gemini-3.7-flash", "qwen3.8-max"}
        for m in LABELS
    ])

    for i, text in enumerate(texts):
        t = str(text)
        if " — " in t:
            out[i, forbid_spaced_em] *= penalty
        if "’" in t:
            out[i, forbid_curly_apos] *= penalty
        if "“" in t or "”" in t:
            out[i, forbid_curly_quote] *= penalty
        if "—" in t:
            out[i, forbid_any_em] *= penalty
        if '"' in t:
            out[i, forbid_straight_quote] *= (penalty * 2.0)

    row_sums = out.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums > 1e-12, row_sums, 1.0)
    return out / row_sums


def evaluate_global_18class_hierarchy(df_train, feats):
    print("\n============================================================================")
    print("   FULL 18-CLASS 2-STAGE DISTRIBUTIONAL HIERARCHY (5-FOLD PROMPT-DISJOINT)")
    print("============================================================================")
    from sklearn.svm import LinearSVC
    from scipy.special import softmax
    from src.features.native_tokenizers import NativeTokenizerExtractor

    texts = df_train["text"].values
    y_all = df_train["model"].map(LABEL_TO_ID).values
    prompts_all = df_train["prompt_id"].values
    labs_all = df_train["model"].map(LAB_OF).values
    unique_labs = sorted(FAMILY_MEMBERS.keys())
    lab_to_id = {l: i for i, l in enumerate(unique_labs)}
    y_lab = np.array([lab_to_id[l] for l in labs_all])

    # Load Extended Pool (38,699 balanced passages) for Stage 1 Family Gatekeeper & Base Readout
    df_ext = pd.read_parquet("data/processed/train_extended.parquet")
    official_set = set(df_train["text"].unique())
    df_ext_clean = df_ext[~df_ext["text"].isin(official_set)].copy().reset_index(drop=True)
    ext_texts = df_ext_clean["text"].astype(str).values
    ext_y = df_ext_clean["model"].map(LABEL_TO_ID).values
    ext_ylab = np.array([lab_to_id[LAB_OF[m]] for m in df_ext_clean["model"].values])
    print(f"Loaded {len(ext_texts)} clean external passages from train_extended.parquet for Stage 1 Gatekeeper.")

    # Pre-extract Native Tokenizer Subword TF-IDF on official train (2,160 rows)
    print("Extracting Native Tokenizer Subword Sequences (o200k + SentencePiece + Qwen BPE)...")
    tok_ext = NativeTokenizerExtractor()
    tok_views_train = {
        "openai_bpe": np.array([" ".join(tok_ext._tokenize_o200k(t)) for t in texts], dtype=object),
        "google_sp": np.array([" ".join(tok_ext._tokenize_deb(t)) for t in texts], dtype=object),
        "qwen_bpe": np.array([" ".join(tok_ext._tokenize_qwen(t)) for t in texts], dtype=object),
    }

    X_dist_all = np.hstack([
        feats["X_intr"],
        feats["X_markov"],
        feats["X_qwen"],
        feats["X_gpt2"],
        feats["X_cross"],
    ])

    # Pre-extract Extended Pool TF-IDF matrices once outside fold loop for 5x speedup!
    print("Pre-extracting TF-IDF matrices on 38k Extended Pool + Official Train...")
    all_pool_texts = np.concatenate([texts, ext_texts])
    ext_vecs_full = []
    for prep, an, lo, hi, mf, wv in [
        (lambda arr: arr, "char", 3, 5, 100000, 1.0),
        (lambda arr: arr, "word", 1, 2, 70000, 0.8),
        (lambda arr: [shape_view(x) for x in arr], "char", 2, 5, 40000, 0.5),
    ]:
        kw = dict(analyzer=an, ngram_range=(lo, hi), lowercase=False, sublinear_tf=True, min_df=3, max_features=mf, dtype=np.float32)
        if an == "word":
            kw["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
        vec_e = TfidfVectorizer(**kw)
        ext_vecs_full.append(vec_e.fit_transform(prep(all_pool_texts)) * wv)
    X_all_pool_sparse = sp.hstack(ext_vecs_full, format="csr")
    X_train_ext_part = X_all_pool_sparse[:len(texts)]
    X_pool_ext_part = X_all_pool_sparse[len(texts):]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fam_accs = []
    singleton_bas = []
    unsupervised_cluster_bas = []
    oracle_group_bas = []
    k2_bas = []

    oof_probs_singleton = np.zeros((len(df_train), 18), dtype=np.float64)
    oof_probs_clustered = np.zeros((len(df_train), 18), dtype=np.float64)
    oof_probs_grouped = np.zeros((len(df_train), 18), dtype=np.float64)

    for fold, (tr_idx, val_idx) in enumerate(sgkf.split(df_train, y_all, groups=prompts_all)):
        y_tr, y_val = y_all[tr_idx], y_all[val_idx]
        ylab_tr, ylab_val = y_lab[tr_idx], y_lab[val_idx]
        tr_texts, val_texts = texts[tr_idx], texts[val_idx]
        tr_p, val_p = prompts_all[tr_idx], prompts_all[val_idx]

        # Unsupervised prompt clusters on validation texts (zero prompt_id leak!)
        val_clusters = cluster_test_prompts(val_texts, cap=18, thr=0.035)

        # 1. Global Structural + Char + Word + Native Tokenizer Subword TF-IDF views
        distort_fn = build_distort_fn(tr_texts, top_k=100)
        v_tr, v_val = [], []
        for prep, an, lo, hi, mf, wv in [
            (lambda arr: [shape_view(x) for x in arr], "char", 2, 6, 40000, 0.6),
            (lambda arr: [function_view(x) for x in arr], "word", 1, 3, 35000, 0.6),
            (distort_fn, "char", 2, 6, 40000, 0.6),
            (lambda arr: arr, "char", 3, 5, 60000, 1.0),
            (lambda arr: arr, "word", 1, 2, 40000, 0.8),
        ]:
            kw = dict(analyzer=an, ngram_range=(lo, hi), lowercase=False, sublinear_tf=True, min_df=2, max_features=mf)
            if an == "word":
                kw["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
            vec = TfidfVectorizer(**kw)
            v_tr.append(vec.fit_transform(prep(tr_texts)) * wv)
            v_val.append(vec.transform(prep(val_texts)) * wv)

        # Add Native Tokenizer Subword N-Gram Views (o200k, SentencePiece, Qwen BPE)
        for t_key, wv in [("openai_bpe", 0.7), ("google_sp", 0.7), ("qwen_bpe", 0.7)]:
            t_arr = np.asarray(tok_views_train[t_key], dtype=object)
            vec_t = TfidfVectorizer(ngram_range=(1, 3), min_df=2, max_features=35000, sublinear_tf=True, token_pattern=r"[^\s]+")
            v_tr.append(vec_t.fit_transform(t_arr[tr_idx]) * wv)
            v_val.append(vec_t.transform(t_arr[val_idx]) * wv)

        Xs_tr = sp.hstack(v_tr, format="csr")
        Xs_val = sp.hstack(v_val, format="csr")

        # Fast slice of pre-extracted 38k Extended Pool ( strictly excluding val_idx! )
        Xext_tr = sp.vstack([X_train_ext_part[tr_idx], X_pool_ext_part], format="csr")
        Xext_val = X_train_ext_part[val_idx]
        fit_ext_y = np.concatenate([y_tr, ext_y])
        fit_ext_ylab = np.concatenate([ylab_tr, ext_ylab])
        fit_ext_w = np.concatenate([np.ones(len(tr_idx), dtype=np.float32), np.full(len(ext_texts), 0.35, dtype=np.float32)])

        svc_fam_ext = LinearSVC(C=0.5, class_weight="balanced", random_state=42).fit(Xext_tr, fit_ext_ylab, sample_weight=fit_ext_w)
        p_fam_ext = softmax(svc_fam_ext.decision_function(Xext_val) * 1.5, axis=1)

        svc_18_ext = LinearSVC(C=0.5, class_weight="balanced", random_state=42).fit(Xext_tr, fit_ext_y, sample_weight=fit_ext_w)
        p_18_ext = softmax(svc_18_ext.decision_function(Xext_val) * 1.5, axis=1)

        # 2. Global Distributional Matrix
        sc = StandardScaler()
        Xd_tr = sc.fit_transform(np.nan_to_num(X_dist_all[tr_idx]))
        Xd_val = sc.transform(np.nan_to_num(X_dist_all[val_idx]))

        # STAGE 1: Enhanced Family Gatekeeper (Multi-Tokenizer + Extended Pool + Distributions + Typography)
        clf_fam_s = LogisticRegression(C=1.5, max_iter=300, class_weight="balanced", random_state=42).fit(Xs_tr, ylab_tr)
        clf_fam_d = LogisticRegression(C=0.1, max_iter=300, class_weight="balanced", random_state=42).fit(Xd_tr, ylab_tr)
        p_fam = 0.40 * p_fam_ext + 0.35 * clf_fam_s.predict_proba(Xs_val) + 0.25 * clf_fam_d.predict_proba(Xd_val)

        # Apply typographic invariants to family probabilities via 18-class projection
        p_18_for_fam = apply_typographic_invariants(p_18_ext, val_texts)
        p_fam_typo = np.zeros_like(p_fam)
        for fam_idx, fam_name in enumerate(unique_labs):
            m_ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS[fam_name]]
            p_fam_typo[:, fam_idx] = p_18_for_fam[:, m_ids].sum(axis=1)
        p_fam = 0.65 * p_fam + 0.35 * p_fam_typo
        p_fam /= np.maximum(p_fam.sum(axis=1, keepdims=True), 1e-12)

        fam_acc = accuracy_score(ylab_val, np.argmax(p_fam, axis=1))
        fam_accs.append(fam_acc)

        # Global 18-class base probabilities (Singleton)
        clf_g_s = LogisticRegression(C=1.5, max_iter=300, class_weight="balanced", random_state=42).fit(Xs_tr, y_tr)
        clf_g_d = LogisticRegression(C=0.05, max_iter=300, class_weight="balanced", random_state=42).fit(Xd_tr, y_tr)
        p_glob_single = (
            0.35 * p_18_ext
            + 0.35 * clf_g_s.predict_proba(Xs_val)
            + 0.30 * clf_g_d.predict_proba(Xd_val)
        )
        p_glob_single = apply_typographic_invariants(p_glob_single, val_texts)

        # Global 18-class Twin Group-Centered + Two-Way Gaussian WPCA
        Xsc_tr = sparse_group_centre(Xs_tr, tr_p)
        clf_gc_s = LogisticRegression(C=1.5, max_iter=300, class_weight="balanced", random_state=42).fit(Xsc_tr, y_tr)

        Xdc_tr_raw = dense_group_centre(X_dist_all[tr_idx], tr_p)
        sc_c = StandardScaler()
        Xdc_tr = sc_c.fit_transform(np.nan_to_num(np.hstack([X_dist_all[tr_idx], Xdc_tr_raw])))
        clf_gc_d = LogisticRegression(C=0.05, max_iter=300, class_weight="balanced", random_state=42).fit(Xdc_tr, y_tr)

        prm_gauss_18 = fit_two_way_gaussian(Xd_tr, y_tr, tr_p, n_classes=18, d_max=96)

        # Evaluate with Unsupervised Prompt Clusters (val_clusters)
        Xsc_val_clust = sparse_group_centre(Xs_val, val_clusters)
        Xdc_val_clust = sc_c.transform(np.nan_to_num(np.hstack([X_dist_all[val_idx], dense_group_centre(X_dist_all[val_idx], val_clusters)])))
        p_gauss_clust = np.exp(score_two_way_gaussian(Xd_val, val_clusters, prm_gauss_18, T=2.5, iters=5, repel=True))
        p_glob_clust = (
            0.35 * p_glob_single
            + 0.25 * clf_gc_s.predict_proba(Xsc_val_clust)
            + 0.20 * clf_gc_d.predict_proba(Xdc_val_clust)
            + 0.20 * p_gauss_clust
        )
        p_glob_clust = apply_typographic_invariants(p_glob_clust, val_texts)

        # Evaluate with Ground-Truth Prompt Groups (val_p)
        Xsc_val_grp = sparse_group_centre(Xs_val, val_p)
        Xdc_val_grp = sc_c.transform(np.nan_to_num(np.hstack([X_dist_all[val_idx], dense_group_centre(X_dist_all[val_idx], val_p)])))
        p_gauss_grp = np.exp(score_two_way_gaussian(Xd_val, val_p, prm_gauss_18, T=2.5, iters=5, repel=True))
        p_glob_grp = (
            0.30 * p_glob_single
            + 0.25 * clf_gc_s.predict_proba(Xsc_val_grp)
            + 0.25 * clf_gc_d.predict_proba(Xdc_val_grp)
            + 0.20 * p_gauss_grp
        )
        p_glob_grp = apply_typographic_invariants(p_glob_grp, val_texts)

        # STAGE 2: Dedicated Within-Family Distributional Specialists (fitted once per fold!)
        fam_spec_single = {}
        fam_spec_clust = {}
        fam_spec_grp = {}
        for fam_idx, fam_name in enumerate(unique_labs):
            members = FAMILY_MEMBERS[fam_name]
            m_ids = [LABEL_TO_ID[m] for m in members]
            if len(m_ids) == 1:
                continue
            f_mask_tr = np.isin(y_tr, m_ids)
            local_m2i = {gid: i for i, gid in enumerate(m_ids)}
            y_f_tr = np.array([local_m2i[g] for g in y_tr[f_mask_tr]])

            clf_f_s = LogisticRegression(C=1.0, max_iter=300, class_weight="balanced", random_state=42).fit(Xs_tr[f_mask_tr], y_f_tr)
            clf_f_d = LogisticRegression(C=0.08, max_iter=300, class_weight="balanced", random_state=42).fit(Xd_tr[f_mask_tr], y_f_tr)
            clf_fc_d = LogisticRegression(C=0.08, max_iter=300, class_weight="balanced", random_state=42).fit(Xdc_tr[f_mask_tr], y_f_tr)

            p_f_base = 0.50 * clf_f_s.predict_proba(Xs_val) + 0.50 * clf_f_d.predict_proba(Xd_val)
            fam_spec_single[fam_idx] = p_f_base
            fam_spec_clust[fam_idx] = 0.50 * p_f_base + 0.50 * clf_fc_d.predict_proba(Xdc_val_clust)
            fam_spec_grp[fam_idx] = 0.50 * p_f_base + 0.50 * clf_fc_d.predict_proba(Xdc_val_grp)

        for mode_probs, spec_dict, out_oof in [
            (p_glob_single.copy(), fam_spec_single, oof_probs_singleton),
            (p_glob_clust.copy(), fam_spec_clust, oof_probs_clustered),
            (p_glob_grp.copy(), fam_spec_grp, oof_probs_grouped),
        ]:
            for fam_idx, fam_name in enumerate(unique_labs):
                members = FAMILY_MEMBERS[fam_name]
                m_ids = [LABEL_TO_ID[m] for m in members]
                if len(m_ids) == 1:
                    mode_probs[:, m_ids[0]] = 0.70 * mode_probs[:, m_ids[0]] + 0.30 * p_fam[:, fam_idx]
                    continue

                p_f_val = spec_dict[fam_idx]
                fam_mass = mode_probs[:, m_ids].sum(axis=1, keepdims=True)
                fam_mass_gated = 0.70 * fam_mass + 0.30 * p_fam[:, [fam_idx]]
                cur_cond = mode_probs[:, m_ids] / np.maximum(fam_mass, 1e-12)
                refined_cond = 0.65 * cur_cond + 0.35 * p_f_val
                refined_cond /= np.maximum(refined_cond.sum(axis=1, keepdims=True), 1e-12)
                mode_probs[:, m_ids] = fam_mass_gated * refined_cond

            mode_probs = apply_typographic_invariants(mode_probs, val_texts)
            out_oof[val_idx] = mode_probs

        ba_s = balanced_accuracy_score(y_val, np.argmax(oof_probs_singleton[val_idx], axis=1))
        ba_c = balanced_accuracy_score(y_val, np.argmax(oof_probs_clustered[val_idx], axis=1))
        ba_g = balanced_accuracy_score(y_val, np.argmax(oof_probs_grouped[val_idx], axis=1))
        k2_s = simulate_k2_balanced_accuracy(
            [ID_TO_LABEL[i] for i in y_val],
            [ID_TO_LABEL[i] for i in np.argmax(oof_probs_singleton[val_idx], axis=1)],
            groups=val_p,
        )
        singleton_bas.append(ba_s)
        unsupervised_cluster_bas.append(ba_c)
        oracle_group_bas.append(ba_g)
        k2_bas.append(k2_s)
        print(f"  Fold {fold}: Family Routing Acc = {fam_acc*100:.2f}% | Singleton BA = {ba_s*100:.2f}% (k~2: {k2_s*100:.2f}%) | Unsupervised Clustered BA = {ba_c*100:.2f}% | Prompt-Centered BA = {ba_g*100:.2f}%")

    print("\n==================== 5-FOLD GLOBAL 18-CLASS SUMMARY ====================")
    print(f"Stage 1 Family Gatekeeper Accuracy (6 Labs):          {np.mean(fam_accs)*100:.2f}% {[f'{s*100:.1f}%' for s in fam_accs]}")
    print(f"Stage 2 Global 18-Class Singleton BA (k=1):           {np.mean(singleton_bas)*100:.2f}% (Simulated k~2 LB: {np.mean(k2_bas)*100:.2f}%)")
    print(f"Stage 2 Global 18-Class Unsupervised Prompt-Cluster:  {np.mean(unsupervised_cluster_bas)*100:.2f}% {[f'{s*100:.1f}%' for s in unsupervised_cluster_bas]}")
    print(f"Stage 2 Global 18-Class Prompt-Group Centered + WPCA: {np.mean(oracle_group_bas)*100:.2f}% {[f'{s*100:.1f}%' for s in oracle_group_bas]}")


def main():
    df_train = pd.read_csv("data/raw/train.csv")
    cache_path = Path("artifacts/features/train_distributions.npz")
    feats = get_or_extract_distributions(df_train, cache_path)

    # Evaluate the Full 18-Class 2-Stage Hierarchical Distributional Pipeline
    evaluate_global_18class_hierarchy(df_train, feats)


if __name__ == "__main__":
    main()
