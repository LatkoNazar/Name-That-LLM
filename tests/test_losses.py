"""Tests for HierarchicalFamilyLoss."""

import torch
import pytest
from src.models.losses import HierarchicalFamilyLoss


def test_hierarchical_loss_forward():
    loss_fn = HierarchicalFamilyLoss(label_smoothing=0.1, family_weight=0.5)
    logits = torch.randn(4, 18, requires_grad=True)
    targets = torch.tensor([0, 5, 11, 17], dtype=torch.long)

    loss = loss_fn(logits, targets)
    assert loss.ndim == 0
    assert loss.item() > 0.0

    # Test backward pass
    loss.backward()
    assert logits.grad is not None
    assert torch.all(torch.isfinite(logits.grad))


def test_hierarchical_penalty():
    loss_fn = HierarchicalFamilyLoss(label_smoothing=0.0, family_weight=1.0)
    
    # Case A: Prediction is within same family (e.g. true=0 Claude-fable-5, pred=1 Claude-opus-4-6)
    logits_intra = torch.zeros(1, 18)
    logits_intra[0, 1] = 10.0  # within Anthropic
    target = torch.tensor([0], dtype=torch.long)
    loss_intra = loss_fn(logits_intra, target).item()

    # Case B: Prediction is in a completely different family (e.g. pred=5 Gemini-3.1)
    logits_inter = torch.zeros(1, 18)
    logits_inter[0, 5] = 10.0  # Google family
    loss_inter = loss_fn(logits_inter, target).item()

    # Inter-family error must be strictly higher than intra-family error!
    assert loss_inter > loss_intra
