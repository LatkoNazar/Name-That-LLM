"""Two-Way Random Effects Gaussian Model with Within-Prompt PCA (WPCA) and Ledoit-Wolf shrinkage."""

import numpy as np
from sklearn.covariance import ledoit_wolf_shrinkage
from sklearn.utils.extmath import randomized_svd


def _lse(A: np.ndarray, axis=None, keepdims: bool = False):
    m = np.max(A, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = np.log(np.sum(np.exp(A - m), axis=axis, keepdims=True)) + m
    if keepdims:
        return out
    return np.squeeze(out, axis=axis) if axis is not None else float(out.item())


def log_softmax_np(L: np.ndarray) -> np.ndarray:
    """Row-wise log-softmax in NumPy."""
    return L - _lse(L, axis=1, keepdims=True)


def fit_two_way_gaussian(
    X,
    y,
    prompts,
    n_classes: int = 18,
    d_max: int = 128,
    lam_floor: float = 1e-4,
    sp_scale: float = 1.0,
) -> dict:
    """Fit Z_i = mu_c + P_p + eps_i using WPCA and Ledoit-Wolf covariance shrinkage."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    N, D = X.shape
    pu, pinv = np.unique(np.asarray(prompts), return_inverse=True)
    G = len(pu)

    mx = X.mean(0)
    sx = X.std(0)
    sx = np.where(sx > 1e-8, sx, 1.0)
    Xs = (X - mx) / sx

    cnt_p = np.bincount(pinv, minlength=G).astype(float)
    Pm = np.zeros((G, D))
    np.add.at(Pm, pinv, Xs)
    Pm /= np.maximum(cnt_p[:, None], 1.0)
    R = Xs - Pm[pinv]

    d = int(min(d_max, max(N - G - 1, 2), D))
    if d < 0.5 * min(R.shape):
        _, _, Vt = randomized_svd(R, n_components=d, n_iter=4, random_state=0)
    else:
        _, _, Vt = np.linalg.svd(R, full_matrices=False)
    V = Vt[:d].T
    Z = Xs @ V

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
    Se = (1.0 - ae) * Se_raw + ae * (np.trace(Se_raw) / d) * np.eye(d)

    Pc = P - P.mean(0)
    Sp_raw = Pc.T @ Pc / max(G - 1, 1) - np.mean(1.0 / np.maximum(cnt_p, 1.0)) * Se_raw
    ap = float(ledoit_wolf_shrinkage(Pc, assume_centered=True))
    tr = max(np.trace(Sp_raw), 1e-8 * np.trace(Se))
    Sp = ((1.0 - ap) * Sp_raw + ap * (tr / d) * np.eye(d)) * sp_scale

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


def score_two_way_gaussian(X, groups, prm: dict, T: float = 2.0, iters: int = 5, repel: bool = True) -> np.ndarray:
    """Score passages under the Two-Way Gaussian marginal likelihood with group centering and repulsion."""
    U = ((np.asarray(X, dtype=np.float64) - prm["mx"]) / prm["sx"]) @ prm["W"]
    m = prm["m"]
    lam = prm["lam"]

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
