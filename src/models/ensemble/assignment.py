"""Cluster-constrained distinct-label assignment via Hungarian matching."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def distinct_assignment(P: np.ndarray, clusters) -> np.ndarray:
    labels = np.asarray(clusters)
    pred = P.argmax(axis=1).astype(np.int64)
    for c in np.unique(labels):
        rows = np.where(labels == c)[0]
        if rows.size < 2:
            continue
        sub = -np.log(np.clip(P[rows], 1e-12, 1.0))
        r, col = linear_sum_assignment(sub)
        pred[rows[r]] = col
    return pred
