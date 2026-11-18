"""Fast Fold-0 Screening of Slice #1, #2, and #3:
1. Morphological, Contraction, Discourse & Positional Anatomy + Bayesian Dirichlet Typography
2. Multi-Depth Causal LM Hidden States (LAYERS = [2, 4, 6, 8, 12, 16, 20, 24]) + Two-Way Gaussian WPCA
3. Embedding-Driven Prompt Clustering (qwen_groups) + Boundary Judges + Sinkhorn Matrix Balancing.

Strictly evaluates on Fold 0 (<250 MB RAM, <3s evaluation after 12s one-time layer cache).
"""

import os
import time
import re
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import softmax, log_softmax
import torch
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, accuracy_score, classification_report, confusion_matrix

from src.diagnostics import report, component_table, log_mlflow
from src.labels import LABELS, LABEL_TO_ID, ID_TO_LABEL, LAB_OF, FAMILY_MEMBERS
from src.metrics import simulate_k2_balanced_accuracy
from src.models.ensemble.sinkhorn import SinkhornBalancer
from src.features.distributions import (
    FUNCTION_WORDS,
    BayesianTypoEncoder,
    extract_morphology_and_positional_anatomy,
    extract_multidepth_hidden_states,
    fit_two_way_gaussian,
    score_two_way_gaussian,
    cluster_test_prompts,
    cluster_prompts_by_embeddings,
)

LAYERS = (2, 4, 6, 8, 12, 16, 20, 24)


def dense_group_centre(X, groups):
    X = np.asarray(X, dtype=np.float64).copy()
    for g in np.unique(groups):
        mask = groups == g
        if mask.sum() >= 2:
            X[mask] -= X[mask].mean(axis=0, keepdims=True)
    return X


def sparse_group_centre(X, groups):
    X = sp.csr_matrix(X)
    _, inv, cnt = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    M = sp.csr_matrix((np.ones(len(inv)), (np.arange(len(inv)), inv)), shape=(X.shape[0], len(cnt)))
    means = sp.diags(1.0 / np.maximum(cnt, 1)) @ (M.T @ X)
    return (X - M @ means).tocsr()


def shape_view(text: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", str(text))


def function_view(text: str) -> str:
    return " ".join(
        w.lower() if w.lower() in FUNCTION_WORDS or not w.isalnum() else "CONTENT"
        for w in re.findall(r"\w+|[^\w\s]", str(text))
    )


def get_or_extract_multidepth(texts, cache_path: Path) -> dict:
    if cache_path.is_file():
        print(f"Loading cached Multi-Depth Hidden States from {cache_path}...")
        z = np.load(cache_path)
        return {k: z[k].astype(np.float32) for k in z.files}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hs_dict = extract_multidepth_hidden_states(texts, model_name="Qwen/Qwen2.5-0.5B", layers=LAYERS, batch_size=16, device=device)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **hs_dict)
    print(f"Cached Multi-Depth Hidden States to {cache_path}!")
    return {k: v.astype(np.float32) for k, v in hs_dict.items()}


def main():
    t0 = time.time()
    df = pd.read_csv("data/raw/train.csv")
    df["lab"] = df["model"].map(LAB_OF)
    texts = df["text"].astype(str).values
    prompts = df["prompt_id"].values
    y_all = df["model"].map(LABEL_TO_ID).values

    unique_labs = sorted(FAMILY_MEMBERS.keys())
    lab2i = {l: i for i, l in enumerate(unique_labs)}
    y_lab = np.array([lab2i[LAB_OF[m]] for m in df["model"]])

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, val_idx = list(sgkf.split(df, y_all, groups=prompts))[0]
    y_tr, y_val = y_all[tr_idx], y_all[val_idx]
    ylab_tr, ylab_val = y_lab[tr_idx], y_lab[val_idx]
    tr_p, val_p = prompts[tr_idx], prompts[val_idx]

    feats = np.load("artifacts/features/train_distributions.npz")
    X_dist_base = np.hstack([feats["X_intr"], feats["X_markov"], feats["X_qwen"], feats["X_gpt2"], feats["X_cross"]])

    X_morph = extract_morphology_and_positional_anatomy(texts)
    X_dist_all = np.hstack([X_dist_base, X_morph])

    BB = os.environ.get("BACKBONE", "qwen")
    hs_dict = get_or_extract_multidepth(texts, Path(f"artifacts/features/{BB}_multidepth.npz"))
    LAYERS = sorted(int(k.split("_")[1]) for k in hs_dict)

    print("\n==================== LAYER-BY-LAYER GAUSS WPCA ABLATION (FOLD 0) ====================")
    layer_lps_grp = []
    layer_lps_single = []
    for l in LAYERS:
        Hl = hs_dict[f"layer_{l}"]
        prm_l = fit_two_way_gaussian(Hl[tr_idx], y_tr, tr_p, n_classes=18, d_max=96)
        lp_l_single = score_two_way_gaussian(Hl[val_idx], None, prm_l, T=2.5)
        lp_l_grp = score_two_way_gaussian(Hl[val_idx], val_p, prm_l, T=2.5, iters=5, repel=True)
        ba_l_s = balanced_accuracy_score(y_val, np.argmax(lp_l_single, axis=1))
        ba_l_g = balanced_accuracy_score(y_val, np.argmax(lp_l_grp, axis=1))
        print(f"  Qwen2.5 Layer {l:2d}: Singleton WPCA BA = {ba_l_s*100:5.2f}% | Prompt-Grouped WPCA BA = {ba_l_g*100:5.2f}%")
        layer_lps_single.append(lp_l_single)
        layer_lps_grp.append(lp_l_grp)

    H_concat = np.hstack([hs_dict[f"layer_{l}"] for l in LAYERS])
    prm_h_all = fit_two_way_gaussian(H_concat[tr_idx], y_tr, tr_p, n_classes=18, d_max=128)
    lp_h_single = score_two_way_gaussian(H_concat[val_idx], None, prm_h_all, T=2.5)

    val_clusters_tfidf = cluster_test_prompts(texts[val_idx], cap=18, thr=0.035)
    H_late = np.hstack([hs_dict[f"layer_{LAYERS[-1]}"][val_idx], hs_dict[f"layer_{LAYERS[-2]}"][val_idx]])
    val_clusters_emb = cluster_prompts_by_embeddings(H_late, cap=18, thr=0.58)

    lp_h_clust = score_two_way_gaussian(H_concat[val_idx], val_clusters_tfidf, prm_h_all, T=2.5, iters=5, repel=True)
    lp_h_grp = score_two_way_gaussian(H_concat[val_idx], val_p, prm_h_all, T=2.5, iters=5, repel=True)
    print(f"  All 8 Layers Concatenated WPCA (d=128): Singleton = {balanced_accuracy_score(y_val, np.argmax(lp_h_single, axis=1))*100:.2f}% | Auto-Clustered = {balanced_accuracy_score(y_val, np.argmax(lp_h_clust, axis=1))*100:.2f}% | Grouped = {balanced_accuracy_score(y_val, np.argmax(lp_h_grp, axis=1))*100:.2f}%")

    rd_h_plain = RidgeClassifier(alpha=20.0, class_weight="balanced", random_state=42).fit(H_concat[tr_idx], y_tr)
    lp_rd_h_single = log_softmax(rd_h_plain.decision_function(H_concat[val_idx]) * 1.5, axis=1)

    H_cent_tr = dense_group_centre(H_concat[tr_idx], tr_p)
    H_cent_val_clust = dense_group_centre(H_concat[val_idx], val_clusters_tfidf)
    H_cent_val_grp = dense_group_centre(H_concat[val_idx], val_p)
    rd_h_cent = RidgeClassifier(alpha=20.0, class_weight="balanced", random_state=42).fit(H_cent_tr, y_tr)
    lp_rd_h_clust = log_softmax(rd_h_cent.decision_function(H_cent_val_clust) * 1.5, axis=1)
    lp_rd_h_grp = log_softmax(rd_h_cent.decision_function(H_cent_val_grp) * 1.5, axis=1)

    v_all = []
    for prep, an, lo, hi, mf, wv in [
        (lambda arr: [shape_view(x) for x in arr], "char", 2, 5, 25000, 0.6),
        (lambda arr: [function_view(x) for x in arr], "word", 1, 3, 25000, 0.6),
        (lambda arr: arr, "char", 3, 5, 35000, 1.0),
        (lambda arr: arr, "word", 1, 2, 25000, 0.8),
    ]:
        kw = dict(analyzer=an, ngram_range=(lo, hi), lowercase=False, sublinear_tf=True, min_df=2, max_features=mf, dtype=np.float32)
        if an == "word":
            kw["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
        v_all.append(TfidfVectorizer(**kw).fit_transform(prep(texts)) * wv)
    Xs_all = sp.hstack(v_all, format="csr")
    Xs_tr, Xs_val = Xs_all[tr_idx], Xs_all[val_idx]

    svc_s = LinearSVC(C=0.4, random_state=42).fit(Xs_tr, y_tr)
    lp_s = log_softmax(svc_s.decision_function(Xs_val) * 1.8, axis=1)

    Xsc_tr = sparse_group_centre(Xs_tr, tr_p)
    svc_sc = LinearSVC(C=0.4, random_state=42).fit(Xsc_tr, y_tr)
    lp_sc_clust = log_softmax(svc_sc.decision_function(sparse_group_centre(Xs_val, val_clusters_tfidf)) * 1.8, axis=1)
    lp_sc_grp = log_softmax(svc_sc.decision_function(sparse_group_centre(Xs_val, val_p)) * 1.8, axis=1)

    bte = BayesianTypoEncoder(alpha=0.5).fit(texts[tr_idx], y_tr, n_classes=18)
    ll_typo_val = bte.transform_log_likelihood(texts[val_idx])

    sc = StandardScaler()
    Xd_tr = sc.fit_transform(np.nan_to_num(X_dist_all[tr_idx]))
    Xd_val = sc.transform(np.nan_to_num(X_dist_all[val_idx]))
    clf_d = LogisticRegression(C=0.05, max_iter=300, random_state=42).fit(Xd_tr, y_tr)
    lp_d = np.log(np.clip(clf_d.predict_proba(Xd_val), 1e-12, 1.0))

    sc_c = StandardScaler()
    Xdc_tr = sc_c.fit_transform(np.nan_to_num(np.hstack([X_dist_all[tr_idx], dense_group_centre(X_dist_all[tr_idx], tr_p)])))
    Xdc_val_clust = sc_c.transform(np.nan_to_num(np.hstack([X_dist_all[val_idx], dense_group_centre(X_dist_all[val_idx], val_clusters_tfidf)])))
    Xdc_val_grp = sc_c.transform(np.nan_to_num(np.hstack([X_dist_all[val_idx], dense_group_centre(X_dist_all[val_idx], val_p)])))
    clf_dc = LogisticRegression(C=0.05, max_iter=300, random_state=42).fit(Xdc_tr, y_tr)
    lp_dc_clust = np.log(np.clip(clf_dc.predict_proba(Xdc_val_clust), 1e-12, 1.0))
    lp_dc_grp = np.log(np.clip(clf_dc.predict_proba(Xdc_val_grp), 1e-12, 1.0))

    TW = float(os.environ.get("TOK_W", "0.0"))
    X6 = np.nan_to_num(np.load("artifacts/features/official_6tokenizers.npz")["X_6tok"])
    def v6(idx, g): return np.hstack([X6[idx], dense_group_centre(X6[idx], g)])
    sc6 = StandardScaler().fit(v6(tr_idx, tr_p))
    clf6 = LogisticRegression(C=0.05, max_iter=500, random_state=42).fit(sc6.transform(v6(tr_idx, tr_p)), y_tr)
    L6 = lambda g: np.log(np.clip(clf6.predict_proba(sc6.transform(np.hstack([X6[val_idx], dense_group_centre(X6[val_idx], g)]))), 1e-12, 1.0))
    sc6r = StandardScaler().fit(X6[tr_idx])
    clf6r = LogisticRegression(C=0.05, max_iter=500, random_state=42).fit(sc6r.transform(X6[tr_idx]), y_tr)
    lp6_s = np.log(np.clip(clf6r.predict_proba(sc6r.transform(X6[val_idx])), 1e-12, 1.0))
    lp6_c, lp6_g = L6(val_clusters_tfidf), L6(val_p)
    print(f"  6-tokenizer alone: singleton BA={balanced_accuracy_score(y_val, lp6_s.argmax(1))*100:.2f}% clust={balanced_accuracy_score(y_val, lp6_c.argmax(1))*100:.2f}% grouped={balanced_accuracy_score(y_val, lp6_g.argmax(1))*100:.2f}%  TOK_W={TW}")

    prm_g = fit_two_way_gaussian(Xd_tr, y_tr, tr_p, n_classes=18, d_max=96)
    lp_gauss_clust = score_two_way_gaussian(Xd_val, val_clusters_tfidf, prm_g, T=2.5, iters=5, repel=True)
    lp_gauss_grp = score_two_way_gaussian(Xd_val, val_p, prm_g, T=2.5, iters=5, repel=True)

    cg_labs = [lab2i["anthropic"], lab2i["zai"]]
    cg_mask_tr = np.isin(ylab_tr, cg_labs)
    cg_mask_val = np.isin(ylab_val, cg_labs)
    y_cg_tr = (ylab_tr[cg_mask_tr] == lab2i["zai"]).astype(int)
    y_cg_val = (ylab_val[cg_mask_val] == lab2i["zai"]).astype(int)

    s_cg1 = LinearSVC(C=0.3, class_weight="balanced", random_state=42).fit(Xs_tr[cg_mask_tr], y_cg_tr).decision_function(Xs_val)
    p_cg1 = softmax(np.column_stack([-s_cg1, s_cg1]) * 1.5, axis=1)
    p_cg2_grp = LogisticRegression(C=0.05, max_iter=300, class_weight="balanced", random_state=42).fit(Xdc_tr[cg_mask_tr], y_cg_tr).predict_proba(Xdc_val_grp)
    p_cg2_clust = LogisticRegression(C=0.05, max_iter=300, class_weight="balanced", random_state=42).fit(Xdc_tr[cg_mask_tr], y_cg_tr).predict_proba(Xdc_val_clust)

    s_cg_h = RidgeClassifier(alpha=15.0, class_weight="balanced", random_state=42).fit(H_concat[tr_idx][cg_mask_tr], y_cg_tr).decision_function(H_concat[val_idx])
    p_cg_h = softmax(np.column_stack([-s_cg_h, s_cg_h]) * 1.5, axis=1)
    s_cg_hc_grp = RidgeClassifier(alpha=15.0, class_weight="balanced", random_state=42).fit(H_cent_tr[cg_mask_tr], y_cg_tr).decision_function(H_cent_val_grp)
    p_cg_hc_grp = softmax(np.column_stack([-s_cg_hc_grp, s_cg_hc_grp]) * 1.5, axis=1)
    s_cg_hc_clust = RidgeClassifier(alpha=15.0, class_weight="balanced", random_state=42).fit(H_cent_tr[cg_mask_tr], y_cg_tr).decision_function(H_cent_val_clust)
    p_cg_hc_clust = softmax(np.column_stack([-s_cg_hc_clust, s_cg_hc_clust]) * 1.5, axis=1)

    q_cg_grp = 0.20 * p_cg1 + 0.45 * p_cg2_grp + 0.15 * p_cg_h + 0.20 * p_cg_hc_grp
    q_cg_clust = 0.20 * p_cg1 + 0.45 * p_cg2_clust + 0.15 * p_cg_h + 0.20 * p_cg_hc_clust

    print("\n==================== FOLD 0 BOUNDARY JUDGE 1: CLAUDE vs GLM ====================")
    cg_pred_f0 = np.argmax(q_cg_grp[cg_mask_val], axis=1)
    print(f"Fold 0 Claude-vs-GLM Balanced Acc: {balanced_accuracy_score(y_cg_val, cg_pred_f0)*100:.2f}% | Overall Acc: {accuracy_score(y_cg_val, cg_pred_f0)*100:.2f}%")

    oqm_names = ["openai", "qwen", "moonshot"]
    oqm_labs = [lab2i[n] for n in oqm_names]
    oqm_m2i = {l: i for i, l in enumerate(oqm_labs)}
    oqm_mask_tr = np.isin(ylab_tr, oqm_labs)
    oqm_mask_val = np.isin(ylab_val, oqm_labs)
    y_oqm_tr = np.array([oqm_m2i[l] for l in ylab_tr[oqm_mask_tr]])
    y_oqm_val = np.array([oqm_m2i[l] for l in ylab_val[oqm_mask_val]])

    p_oqm1 = softmax(LinearSVC(C=0.3, class_weight="balanced", random_state=42).fit(Xs_tr[oqm_mask_tr], y_oqm_tr).decision_function(Xs_val) * 1.5, axis=1)
    p_oqm2_grp = LogisticRegression(C=0.05, max_iter=300, class_weight="balanced", random_state=42).fit(Xdc_tr[oqm_mask_tr], y_oqm_tr).predict_proba(Xdc_val_grp)
    p_oqm2_clust = LogisticRegression(C=0.05, max_iter=300, class_weight="balanced", random_state=42).fit(Xdc_tr[oqm_mask_tr], y_oqm_tr).predict_proba(Xdc_val_clust)
    p_oqm_h = softmax(RidgeClassifier(alpha=15.0, class_weight="balanced", random_state=42).fit(H_concat[tr_idx][oqm_mask_tr], y_oqm_tr).decision_function(H_concat[val_idx]) * 1.5, axis=1)
    p_oqm_hc_grp = softmax(RidgeClassifier(alpha=15.0, class_weight="balanced", random_state=42).fit(H_cent_tr[oqm_mask_tr], y_oqm_tr).decision_function(H_cent_val_grp) * 1.5, axis=1)
    p_oqm_hc_clust = softmax(RidgeClassifier(alpha=15.0, class_weight="balanced", random_state=42).fit(H_cent_tr[oqm_mask_tr], y_oqm_tr).decision_function(H_cent_val_clust) * 1.5, axis=1)

    q_oqm_grp = 0.20 * p_oqm1 + 0.45 * p_oqm2_grp + 0.15 * p_oqm_h + 0.20 * p_oqm_hc_grp
    q_oqm_clust = 0.20 * p_oqm1 + 0.45 * p_oqm2_clust + 0.15 * p_oqm_h + 0.20 * p_oqm_hc_clust

    print("==================== FOLD 0 BOUNDARY JUDGE 2: OPENAI vs QWEN vs MOONSHOT ====================")
    oqm_pred_f0 = np.argmax(q_oqm_grp[oqm_mask_val], axis=1)
    print(f"Fold 0 OpenAI-vs-Qwen-vs-Kimi Balanced Acc: {balanced_accuracy_score(y_oqm_val, oqm_pred_f0)*100:.2f}% | Overall Acc: {accuracy_score(y_oqm_val, oqm_pred_f0)*100:.2f}%")

    lp_single = 0.40 * lp_s + 0.40 * lp_d + 0.10 * lp_h_single + 0.10 * lp_rd_h_single + 0.55 * ll_typo_val + TW * lp6_s

    lp_clust = (
        0.22 * lp_single
        + 0.20 * lp_sc_clust
        + 0.22 * lp_dc_clust
        + 0.18 * lp_gauss_clust
        + 0.10 * lp_h_clust
        + 0.08 * lp_rd_h_clust
        + 0.35 * ll_typo_val + TW * lp6_c
    )

    lp_grp = (
        0.18 * lp_single
        + 0.20 * lp_sc_grp
        + 0.24 * lp_dc_grp
        + 0.20 * lp_gauss_grp
        + 0.10 * lp_h_grp
        + 0.08 * lp_rd_h_grp
        + 0.35 * ll_typo_val + TW * lp6_g
    )

    p_single = softmax(lp_single, axis=1)
    p_clust = softmax(lp_clust, axis=1)
    p_grp = softmax(lp_grp, axis=1)

    claude_ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["anthropic"]]
    glm_ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["zai"]]
    openai_ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["openai"]]
    qwen_ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["qwen"]]
    kimi_ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["moonshot"]]

    for P_mat, q_cg, q_oqm in [(p_clust, q_cg_clust, q_oqm_clust), (p_grp, q_cg_grp, q_oqm_grp)]:
        m_c = P_mat[:, claude_ids].sum(axis=1, keepdims=True)
        m_g = P_mat[:, glm_ids].sum(axis=1, keepdims=True)
        m_cg = m_c + m_g
        new_mc = m_cg * (0.55 * (m_c / np.maximum(m_cg, 1e-12)) + 0.45 * q_cg[:, [0]])
        new_mg = m_cg * (0.55 * (m_g / np.maximum(m_cg, 1e-12)) + 0.45 * q_cg[:, [1]])
        P_mat[:, claude_ids] *= (new_mc / np.maximum(m_c, 1e-12))
        P_mat[:, glm_ids] *= (new_mg / np.maximum(m_g, 1e-12))

        m_o = P_mat[:, openai_ids].sum(axis=1, keepdims=True)
        m_q = P_mat[:, qwen_ids].sum(axis=1, keepdims=True)
        m_k = P_mat[:, kimi_ids].sum(axis=1, keepdims=True)
        m_oqm = m_o + m_q + m_k
        new_mo = m_oqm * (0.55 * (m_o / np.maximum(m_oqm, 1e-12)) + 0.45 * q_oqm[:, [0]])
        new_mq = m_oqm * (0.55 * (m_q / np.maximum(m_oqm, 1e-12)) + 0.45 * q_oqm[:, [1]])
        new_mk = m_oqm * (0.55 * (m_k / np.maximum(m_oqm, 1e-12)) + 0.45 * q_oqm[:, [2]])
        P_mat[:, openai_ids] *= (new_mo / np.maximum(m_o, 1e-12))
        P_mat[:, qwen_ids] *= (new_mq / np.maximum(m_q, 1e-12))
        P_mat[:, kimi_ids] *= (new_mk / np.maximum(m_k, 1e-12))

    FW = float(os.environ.get("FAM_W", "0.0"))
    PB = float(os.environ.get("FAM_PRIOR_BOOST", "0.0"))
    fam_of_cls = np.array([lab2i[LAB_OF[ID_TO_LABEL[i]]] for i in range(18)])
    prm_fh = fit_two_way_gaussian(H_concat[tr_idx], ylab_tr, tr_p, n_classes=6, d_max=128)
    lpf_h_clust = score_two_way_gaussian(H_concat[val_idx], val_clusters_tfidf, prm_fh, T=2.5, iters=5, repel=True)
    lpf_h_grp = score_two_way_gaussian(H_concat[val_idx], val_p, prm_fh, T=2.5, iters=5, repel=True)
    clf_f = LogisticRegression(C=0.05, max_iter=300, class_weight="balanced", random_state=42).fit(Xdc_tr, ylab_tr)
    lpf_d_clust = np.log(np.clip(clf_f.predict_proba(Xdc_val_clust), 1e-12, 1.0))
    lpf_d_grp = np.log(np.clip(clf_f.predict_proba(Xdc_val_grp), 1e-12, 1.0))
    prior_f = np.bincount(ylab_tr, minlength=6) / len(ylab_tr)
    lpf_clust = log_softmax(0.6 * lpf_h_clust + 0.4 * lpf_d_clust + PB * np.log(prior_f), axis=1)
    lpf_grp = log_softmax(0.6 * lpf_h_grp + 0.4 * lpf_d_grp + PB * np.log(prior_f), axis=1)
    print(f"  family judge alone: clust famBA={balanced_accuracy_score(ylab_val, lpf_clust.argmax(1))*100:.2f}% grouped famBA={balanced_accuracy_score(ylab_val, lpf_grp.argmax(1))*100:.2f}% FAM_W={FW}")
    for P_mat, lpf in [(p_clust, lpf_clust), (p_grp, lpf_grp)]:
        fam_mass = np.stack([P_mat[:, fam_of_cls == f].sum(1) for f in range(6)], axis=1)
        new_mass = np.exp((1 - FW) * np.log(np.maximum(fam_mass, 1e-12)) + FW * lpf)
        new_mass /= new_mass.sum(1, keepdims=True)
        P_mat *= (new_mass / np.maximum(fam_mass, 1e-12))[:, fam_of_cls]

    balancer = SinkhornBalancer(max_iter=30, blend_weight=0.30)
    p_clust_sink = balancer.balance(p_clust)
    p_grp_sink = balancer.balance(p_grp)

    p_fam_f0 = np.zeros((len(val_idx), len(unique_labs)))
    for fam_idx, fam_name in enumerate(unique_labs):
        m_ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS[fam_name]]
        p_fam_f0[:, fam_idx] = p_grp_sink[:, m_ids].sum(axis=1)
    fam_pred_f0 = np.argmax(p_fam_f0, axis=1)

    ba_single = balanced_accuracy_score(y_val, np.argmax(p_single, axis=1))
    k2_single = simulate_k2_balanced_accuracy(
        [ID_TO_LABEL[i] for i in y_val],
        [ID_TO_LABEL[i] for i in np.argmax(p_single, axis=1)],
        groups=val_p,
    )
    ba_clust = balanced_accuracy_score(y_val, np.argmax(p_clust, axis=1))
    ba_clust_sink = balanced_accuracy_score(y_val, np.argmax(p_clust_sink, axis=1))
    ba_grp = balanced_accuracy_score(y_val, np.argmax(p_grp, axis=1))
    ba_grp_sink = balanced_accuracy_score(y_val, np.argmax(p_grp_sink, axis=1))

    print("\n==================== FOLD 0 GLOBAL 18-CLASS RESULTS (SLICE #1 + #2 + #3) ====================")
    print(f"Total Runtime: {time.time()-t0:.1f}s")
    print(f"1. Fold 0 6-Family Overall Acc:                         {accuracy_score(ylab_val, fam_pred_f0)*100:.2f}% | Macro BA: {balanced_accuracy_score(ylab_val, fam_pred_f0)*100:.2f}%")
    print(f"2. Fold 0 18-Class Singleton BA (k=1):                  {ba_single*100:.2f}% (Simulated Public LB k~2: {k2_single*100:.2f}%)")
    print(f"3. Fold 0 18-Class Unsupervised Prompt-Cluster BA:      {ba_clust*100:.2f}% -> With Sinkhorn: {ba_clust_sink*100:.2f}%!")
    print(f"4. Fold 0 18-Class Prompt-Centered + Gauss WPCA BA:     {ba_grp*100:.2f}% -> With Sinkhorn: {ba_grp_sink*100:.2f}%!")

    component_table(y_val, {
        "sparse_svc_singleton": lp_s,
        "dist_lr_singleton": lp_d,
        "hidden_wpca_singleton": lp_h_single,
        "hidden_ridge_singleton": lp_rd_h_single,
        "typo_bayes": ll_typo_val,
        "tokenizers6_singleton": lp6_s,
        "sparse_centered_clust": lp_sc_clust,
        "sparse_centered_grouped": lp_sc_grp,
        "dist_centered_clust": lp_dc_clust,
        "dist_centered_grouped": lp_dc_grp,
        "dist_gauss_clust": lp_gauss_clust,
        "dist_gauss_grouped": lp_gauss_grp,
        "hidden_wpca_clust": lp_h_clust,
        "hidden_wpca_grouped": lp_h_grp,
        "hidden_ridge_clust": lp_rd_h_clust,
        "hidden_ridge_grouped": lp_rd_h_grp,
    })
    run_params = {"tok_w": TW, "layers": str(LAYERS), "backbone": BB, "fold": 0}
    for tag, P_, g_ in [(f"fold0[{BB}]/singleton", p_single, None), (f"fold0[{BB}]/cluster_sinkhorn", p_clust_sink, val_clusters_tfidf), (f"fold0[{BB}]/grouped_sinkhorn", p_grp_sink, val_p)]:
        rep = report(tag, y_val, P_, groups=val_p, params=run_params)
        log_mlflow(tag, run_params, rep)


if __name__ == "__main__":
    main()
