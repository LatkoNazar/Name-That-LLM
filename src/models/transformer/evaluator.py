"""Live multi-metric epoch evaluator for Kaggle competition monitoring."""

from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from src.labels import LABELS, LABEL_TO_ID, FAMILY_MEMBERS
from src.metrics import compute_balanced_accuracy, simulate_k2_balanced_accuracy


class LiveEpochEvaluator:
    """Computes comprehensive competition metrics on validation predictions at each epoch."""

    def __init__(
        self,
        val_true: np.ndarray,
        val_groups: np.ndarray,
        k2_iterations: int = 30,
        seed: int = 42,
    ):
        """
        Args:
            val_true: (N,) ground-truth integer labels [0..17] or string model names.
            val_groups: (N,) string prompt_id grouping values.
            k2_iterations: Subsampling iterations for simulated k≈2 metric.
            seed: PRNG seed for reproducibility.
        """
        # Ensure integer targets
        if isinstance(val_true[0], str):
            self.val_true = np.array([LABEL_TO_ID[m] for m in val_true], dtype=np.int64)
            self.val_true_str = np.asarray(val_true, dtype=str)
        else:
            self.val_true = np.asarray(val_true, dtype=np.int64)
            self.val_true_str = np.array([LABELS[i] for i in self.val_true], dtype=str)

        self.val_groups = np.asarray(val_groups, dtype=str)
        self.k2_iterations = k2_iterations
        self.seed = seed

        # Precompute family integer IDs
        self.family_ids: Dict[str, List[int]] = {
            "claude": [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["anthropic"]],
            "gpt": [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["openai"]],
            "gemini": [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["google"]],
            "glm": [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["zai"]],
        }

    def evaluate(self, val_probs: np.ndarray) -> Dict[str, float]:
        """Compute full benchmark suite for validation predictions.

        Args:
            val_probs: (N, 18) predicted probability matrix.

        Returns:
            Dictionary containing:
            - val_balanced_accuracy: Official Kaggle Balanced Accuracy.
            - val_k2_balanced_accuracy: Simulated hidden-test score.
            - family_ba_claude, family_ba_gpt, family_ba_gemini, family_ba_glm.
        """
        preds = np.argmax(val_probs, axis=1)
        preds_str = np.array([LABELS[i] for i in preds], dtype=str)

        # 1. Official Kaggle Balanced Accuracy
        overall_ba = float(compute_balanced_accuracy(self.val_true_str, preds_str))

        # 2. Simulated Public Leaderboard (k≈2) score
        k2_ba = float(
            simulate_k2_balanced_accuracy(
                self.val_true_str,
                preds_str,
                self.val_groups,
                n_iterations=self.k2_iterations,
                seed=self.seed,
            )
        )

        metrics = {
            "val_balanced_accuracy": overall_ba,
            "val_k2_balanced_accuracy": k2_ba,
        }

        # 3. Within-Family Accuracies
        for family_name, member_ids in self.family_ids.items():
            mask = np.isin(self.val_true, member_ids)
            if np.any(mask):
                y_sub = self.val_true[mask]
                sub_probs = val_probs[mask][:, member_ids]
                # Argmax strictly within family subset
                sub_preds = np.array([member_ids[i] for i in np.argmax(sub_probs, axis=1)])
                fam_ba = float(balanced_accuracy_score(y_sub, sub_preds))
                metrics[f"family_ba_{family_name}"] = fam_ba

        return metrics

    def format_dashboard(
        self,
        metrics: Dict[str, float],
        epoch: int,
        total_epochs: int,
        loss: float,
        best_ba: float,
    ) -> str:
        """Format an informative live terminal dashboard string."""
        ba = metrics["val_balanced_accuracy"]
        k2 = metrics["val_k2_balanced_accuracy"]
        is_best = "🔥 [NEW BEST]" if ba > best_ba else ""

        claude_ba = metrics.get("family_ba_claude", 0.0)
        gpt_ba = metrics.get("family_ba_gpt", 0.0)
        gemini_ba = metrics.get("family_ba_gemini", 0.0)
        glm_ba = metrics.get("family_ba_glm", 0.0)

        lines = [
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
            f"  Epoch {epoch}/{total_epochs} | Loss: {loss:.4f} | Kaggle BA: {ba:.4f} ({ba*100:.2f}%) {is_best}",
            f"  ├─ Simulated Public LB (k≈2): {k2:.4f} ({k2*100:.2f}%)",
            f"  └─ Family Breakdown:",
            f"      ├─ Claude (Anthropic, 5 models): {claude_ba*100:.1f}%",
            f"      ├─ GPT (OpenAI, 5 models):        {gpt_ba*100:.1f}%",
            f"      ├─ Gemini (Google, 4 models):     {gemini_ba*100:.1f}%",
            f"      └─ GLM (ZHIPU, 2 models):         {glm_ba*100:.1f}%",
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━",
        ]
        return "\n".join(lines)
