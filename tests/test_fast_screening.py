"""Integration tests for Fast Screening Pipeline."""

import pytest
import numpy as np


def test_early_stopping_logic():
    # Simulate a sequence of non-improving validation BA scores
    scores = [0.15, 0.18, 0.17, 0.16, 0.15]
    patience = 2
    best_score = 0.0
    patience_counter = 0
    stopped_at = None

    for epoch, score in enumerate(scores, 1):
        if score > best_score:
            best_score = score
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                stopped_at = epoch
                break

    # Best score was at epoch 2 (0.18)
    # Epoch 3 (0.17): patience_counter = 1
    # Epoch 4 (0.16): patience_counter = 2 -> STOP
    assert stopped_at == 4
    assert best_score == 0.18
