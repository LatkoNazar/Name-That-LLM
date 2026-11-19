"""Unsupervised capped agglomerative prompt clustering on texts or embeddings."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def _capped_agglomerative(S: np.ndarray, cap: int, thr: float) -> np.ndarray:
    n = len(S)
    if n < 2:
        return np.arange(n)
    sim = S.astype(np.float32, copy=True)
    np.fill_diagonal(sim, -np.inf)
    size = np.ones(n, dtype=np.int32)
    alive = np.ones(n, dtype=bool)
    labels = np.arange(n)
    while True:
        ok = (size[:, None] + size[None, :] <= cap) & alive[:, None] & alive[None, :]
        masked = np.where(ok, sim, -np.inf)
        i, j = divmod(int(np.argmax(masked)), n)
        if not np.isfinite(masked[i, j]) or masked[i, j] < thr:
            break
        merged = (size[i] * sim[i] + size[j] * sim[j]) / (size[i] + size[j])
        sim[i] = merged
        sim[:, i] = merged
        sim[i, i] = -np.inf
        sim[j] = -np.inf
        sim[:, j] = -np.inf
        size[i] += size[j]
        alive[j] = False
        labels[labels == j] = i
    return labels


def cluster_test_prompts(texts, cap: int = 18, thr: float = 0.04) -> np.ndarray:
    """Group passages answering the same unknown prompt via TF-IDF cosine similarity."""
    n = len(texts)
    if n < 2:
        return np.arange(n)
    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.10)
    Xc = vec.fit_transform([str(t) for t in texts])
    S = (Xc @ Xc.T).toarray().astype(np.float32)
    return _capped_agglomerative(S, cap=cap, thr=thr)


def cluster_prompts_by_embeddings(emb_matrix: np.ndarray, cap: int = 18, thr: float = 0.55) -> np.ndarray:
    """Group passages answering the same unknown prompt via L2-normalized embedding similarity."""
    E = np.asarray(emb_matrix, dtype=np.float32)
    E_norm = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)
    S = (E_norm @ E_norm.T).astype(np.float32)
    return _capped_agglomerative(S, cap=cap, thr=thr)
