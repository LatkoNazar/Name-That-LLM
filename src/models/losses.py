"""Loss functions for fine-grained LLM attribution.

Includes HierarchicalFamilyLoss which combines label-smoothed 18-class
cross-entropy with family-level probability pooling.
"""

from typing import Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.labels import LABELS, FAMILY_MEMBERS, LAB_OF

# Mapping from 18 classes to 6 family IDs [0..5]
FAMILY_NAMES = ["anthropic", "openai", "google", "zai", "moonshot", "qwen"]
FAMILY_TO_ID = {f: i for i, f in enumerate(FAMILY_NAMES)}
CLASS_TO_FAMILY_ID = [FAMILY_TO_ID[LAB_OF[label]] for label in LABELS]


class HierarchicalFamilyLoss(nn.Module):
    """Hierarchical loss: 18-class smoothed CE + 6-family pooled CE.

    Penalizes cross-family errors (e.g. predicting Claude instead of Gemini)
    more heavily than intra-family sibling errors (e.g. Gemini-3.6 vs 3.7).
    Requires zero additional network parameters.
    """

    def __init__(
        self,
        label_smoothing: float = 0.10,
        family_weight: float = 0.50,
        device: str = "cpu",
    ):
        super().__init__()
        self.label_smoothing = label_smoothing
        self.family_weight = family_weight
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        # Precompute family mask tensor: shape (6, 18)
        mask = torch.zeros(len(FAMILY_NAMES), len(LABELS), dtype=torch.float32)
        for class_idx, fam_idx in enumerate(CLASS_TO_FAMILY_ID):
            mask[fam_idx, class_idx] = 1.0
        self.register_buffer("family_mask", mask)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute hierarchical loss.

        Args:
            logits: (batch_size, 18) model unnormalized logits.
            targets: (batch_size,) integer class indices [0..17].

        Returns:
            Scalar loss tensor.
        """
        # 1. Fine-grained 18-class smoothed cross-entropy
        l_fine = self.ce_loss(logits, targets)

        if self.family_weight <= 0.0:
            return l_fine

        # 2. Family-level pooled cross-entropy
        # Pool probabilities into families: P(family) = sum_{m in family} P(m)
        probs = F.softmax(logits, dim=-1)  # (B, 18)
        family_probs = torch.matmul(probs, self.family_mask.t().to(logits.device))  # (B, 6)
        # Avoid log(0)
        family_log_probs = torch.log(family_probs.clamp(min=1e-7))

        # Map ground-truth target classes to family targets
        target_families = torch.tensor(
            [CLASS_TO_FAMILY_ID[t.item()] for t in targets],
            dtype=torch.long,
            device=targets.device,
        )
        l_family = F.nll_loss(family_log_probs, target_families)

        return l_fine + self.family_weight * l_family
