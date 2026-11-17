"""
sinkhorn.py — Sinkhorn-Knopp Matrix Balancing for Test-Time Class Marginal Correction.

Corrects probability matrices for Balanced Accuracy (mean recall across classes)
by rescaling class columns so predicted marginal frequencies match target priors.
Prevents common classes from starving rare classes under argmax.
"""

import numpy as np


class SinkhornBalancer:
    """
    Sinkhorn-Knopp algorithm for iterative matrix balancing.
    
    Rescales a non-negative probability matrix P (N x K) so that:
      - row sums match row marginals r (uniform 1/N by default)
      - column sums match column marginals c (target class priors)
    """

    def __init__(self, max_iter: int = 50, tol: float = 1e-4, blend_weight: float = 0.30):
        self.max_iter = max_iter
        self.tol = tol
        self.blend_weight = blend_weight

    def balance(
        self,
        P: np.ndarray,
        target_col_priors: np.ndarray = None,
    ) -> np.ndarray:
        """
        Apply Sinkhorn-Knopp balancing to probability matrix P.

        Args:
            P: Shape (N, K) non-negative probability matrix.
            target_col_priors: Shape (K,) target marginal distribution across classes.
                               If None, defaults to uniform 1/K.

        Returns:
            P_balanced: Shape (N, K) balanced probability matrix.
        """
        N, K = P.shape
        if N == 0 or K == 0:
            return P

        # Default to uniform target distribution if not provided
        if target_col_priors is None:
            c = np.full(K, 1.0 / K, dtype=np.float64)
        else:
            c = np.asarray(target_col_priors, dtype=np.float64)
            c = c / np.sum(c)

        r = np.full(N, 1.0 / N, dtype=np.float64)

        # Avoid zero elements
        M = np.maximum(P.astype(np.float64), 1e-12)

        # Sinkhorn-Knopp iteration
        u = np.ones(N, dtype=np.float64)
        v = np.ones(K, dtype=np.float64)

        for _ in range(self.max_iter):
            # Row scaling
            denom_u = np.dot(M, v)
            denom_u = np.maximum(denom_u, 1e-12)
            u = r / denom_u

            # Column scaling
            denom_v = np.dot(M.T, u)
            denom_v = np.maximum(denom_v, 1e-12)
            v = c / denom_v

            # Convergence check
            row_sums = u * np.dot(M, v)
            if np.max(np.abs(row_sums - r)) < self.tol:
                break

        # Re-scale matrix: P_scaled = diag(u) * M * diag(v)
        P_scaled = u[:, None] * M * v[None, :]
        # Re-normalize rows to strictly sum to 1.0
        row_sums_scaled = P_scaled.sum(axis=1, keepdims=True)
        P_scaled = P_scaled / np.maximum(row_sums_scaled, 1e-12)

        # Log-space blending with original probabilities
        if self.blend_weight > 0.0:
            log_orig = np.log(np.maximum(P, 1e-12))
            log_scaled = np.log(np.maximum(P_scaled, 1e-12))
            log_blend = (1.0 - self.blend_weight) * log_orig + self.blend_weight * log_scaled
            
            # Softmax to return to simplex
            log_blend -= np.max(log_blend, axis=1, keepdims=True)
            exp_blend = np.exp(log_blend)
            P_final = exp_blend / exp_blend.sum(axis=1, keepdims=True)
            return P_final

        return P_scaled
