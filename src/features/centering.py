"""Prompt Topic Mean Centering Transformer.

Removes prompt topic variance (mu_prompt) across multi-passage prompt clusters,
isolating model-specific stylometric and linguistic residuals.
"""

from typing import Any, Optional, Sequence, Union
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.base import BaseEstimator, TransformerMixin


class PromptCenteringTransformer(BaseEstimator, TransformerMixin):
    """Removes prompt topic bias by subtracting group means.
    
    In training (fit_transform): subtracts known prompt group means for multi-passage prompts.
    In inference (transform):
      - If prompt_ids is supplied, subtracts multi-passage prompt group means.
      - If prompt_ids is None, performs unsupervised clustering using pairwise cosine similarity
        (threshold default=0.85) and subtracts cluster means for clusters of size > 1.
    """

    def __init__(self, fallback_global_mean: bool = False):
        self.fallback_global_mean = fallback_global_mean
        self.global_mean_: Optional[np.ndarray] = None
        self.n_features_in_: Optional[int] = None

    def fit(
        self,
        X: np.ndarray,
        y: Optional[Any] = None,
        prompt_ids: Optional[Sequence[Any]] = None,
    ) -> "PromptCenteringTransformer":
        """Fit transformer by computing feature dimensionality and global mean fallback."""
        X_arr = np.asarray(X, dtype=np.float32)
        self.n_features_in_ = X_arr.shape[1]
        self.global_mean_ = np.mean(X_arr, axis=0, dtype=np.float32)
        return self

    def _center_by_groups(
        self,
        X: np.ndarray,
        group_keys: np.ndarray,
    ) -> np.ndarray:
        """Vectorized group mean subtraction for groups with size > 1."""
        unique_groups, inverse_indices, group_counts = np.unique(
            group_keys, return_inverse=True, return_counts=True
        )
        K = len(unique_groups)
        D = X.shape[1]

        group_sums = np.zeros((K, D), dtype=np.float64)
        np.add.at(group_sums, inverse_indices, X.astype(np.float64))
        group_means = (group_sums / group_counts[:, np.newaxis]).astype(X.dtype)

        multi_mask = (group_counts[inverse_indices] > 1)
        X_centered = X.copy()
        X_centered[multi_mask] -= group_means[inverse_indices[multi_mask]]
        if self.fallback_global_mean and self.global_mean_ is not None:
            X_centered[~multi_mask] -= self.global_mean_
        return X_centered

    def fit_transform(
        self,
        X: np.ndarray,
        prompt_ids: Union[Sequence[Any], np.ndarray, pd.Series],
        y: Optional[Any] = None,
    ) -> np.ndarray:
        """Fit global statistics and subtract group mean mu_prompt for multi-passage prompt groups."""
        self.fit(X, y=y, prompt_ids=prompt_ids)

        if isinstance(prompt_ids, (pd.Series, pd.Index)):
            p_ids = prompt_ids.astype(str).to_numpy()
        else:
            p_ids = np.asarray(prompt_ids, dtype=object)

        return self._center_by_groups(np.asarray(X, dtype=np.float32), p_ids)

    def transform(
        self,
        X: np.ndarray,
        prompt_ids: Optional[Union[Sequence[Any], float]] = None,
        pairwise_similarity_threshold: float = 0.85,
    ) -> np.ndarray:
        """Test-time centering.
        
        If prompt_ids is provided as an array/series/list, uses exact group mean subtraction.
        If prompt_ids is a float or None, uses cosine similarity graph clustering.
        """
        if isinstance(prompt_ids, (float, int)):
            pairwise_similarity_threshold = float(prompt_ids)
            prompt_ids = None

        X_arr = np.asarray(X, dtype=np.float32)

        if prompt_ids is not None:
            if isinstance(prompt_ids, (pd.Series, pd.Index)):
                p_ids = prompt_ids.astype(str).to_numpy()
            else:
                p_ids = np.asarray(prompt_ids, dtype=object)
            return self._center_by_groups(X_arr, p_ids)

        n_samples = len(X_arr)
        if n_samples <= 1:
            return X_arr.copy()

        norms = np.linalg.norm(X_arr, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        U = X_arr / norms

        sim_matrix = np.clip(U @ U.T, -1.0, 1.0)
        adjacency = (sim_matrix >= pairwise_similarity_threshold).astype(np.int32)
        _, cluster_labels = connected_components(adjacency, directed=False)

        return self._center_by_groups(X_arr, cluster_labels)


def dense_group_center(X: np.ndarray, groups: Sequence[Any]) -> np.ndarray:
    """Subtract group mean from each row of a dense feature matrix."""
    arr = np.asarray(X, dtype=np.float32)
    _, inv, counts = np.unique(np.asarray(groups, dtype=object), return_inverse=True, return_counts=True)
    sums = np.zeros((len(counts), arr.shape[1]), dtype=np.float32)
    np.add.at(sums, inv, arr)
    sums /= counts[:, None].astype(np.float32)
    out = arr.copy()
    out -= sums[inv]
    return out


def sparse_group_center(X: sp.spmatrix, groups: Sequence[Any]) -> sp.csr_matrix:
    """Subtract group mean from each row of a sparse matrix."""
    codes, _ = pd.factorize(pd.Series(groups))
    n_rows = len(groups)
    n_groups = int(codes.max()) + 1
    G = sp.csr_matrix(
        (np.ones(n_rows, dtype=np.float32), (np.arange(n_rows), codes)),
        shape=(n_rows, n_groups),
    )
    inv_counts = sp.diags(1.0 / np.maximum(np.asarray(G.sum(axis=0)).ravel(), 1.0))
    return (X - G @ (inv_counts @ (G.T @ X))).tocsr()


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization safe against zero vectors."""
    arr = np.asarray(X, dtype=np.float32)
    norms = np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)
    return arr / norms
