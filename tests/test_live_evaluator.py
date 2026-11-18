"""Unit tests for LiveEpochEvaluator."""

import numpy as np
import pytest
from src.labels import LABELS
from src.models.transformer.evaluator import LiveEpochEvaluator


def test_live_epoch_evaluator_metrics():
    # 36 samples: 2 of each of the 18 classes
    val_true = np.repeat(np.arange(18), 2)
    val_groups = np.repeat([f"p{i:03d}" for i in range(18)], 2)

    evaluator = LiveEpochEvaluator(val_true=val_true, val_groups=val_groups, k2_iterations=10, seed=42)

    # Perfect prediction matrix
    val_probs = np.zeros((36, 18), dtype=np.float32)
    for i, t in enumerate(val_true):
        val_probs[i, t] = 1.0

    metrics = evaluator.evaluate(val_probs)

    assert "val_balanced_accuracy" in metrics
    assert "val_k2_balanced_accuracy" in metrics
    assert metrics["val_balanced_accuracy"] == 1.0
    assert metrics["val_k2_balanced_accuracy"] == 1.0

    # Check family accuracies exist
    assert "family_ba_claude" in metrics
    assert "family_ba_gpt" in metrics
    assert "family_ba_gemini" in metrics
    assert "family_ba_glm" in metrics
    assert metrics["family_ba_claude"] == 1.0


def test_live_epoch_evaluator_dashboard_format():
    val_true = np.arange(18)
    val_groups = np.array([f"p{i}" for i in range(18)])
    evaluator = LiveEpochEvaluator(val_true=val_true, val_groups=val_groups, k2_iterations=5)

    metrics = {
        "val_balanced_accuracy": 0.225,
        "val_k2_balanced_accuracy": 0.218,
        "family_ba_claude": 0.45,
        "family_ba_gpt": 0.38,
        "family_ba_gemini": 0.40,
        "family_ba_glm": 0.55,
    }

    dash = evaluator.format_dashboard(metrics, epoch=1, total_epochs=6, loss=2.85, best_ba=0.20)
    assert "Epoch 1/6" in dash
    assert "Kaggle BA: 0.2250 (22.50%)" in dash
    assert "Simulated Public LB (k≈2): 0.2180" in dash
    assert "Claude (Anthropic, 5 models): 45.0%" in dash
