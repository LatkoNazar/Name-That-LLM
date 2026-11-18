"""Unit tests for PreTokenizedDataset and Dynamic Batch Collator."""

import pytest
import torch
from src.models.transformer.dataset import PreTokenizedDataset, create_dynamic_collator


def test_pretokenized_dataset_indexing():
    input_ids = [[1, 2, 3], [4, 5]]
    attention_mask = [[1, 1, 1], [1, 1]]
    labels = [0, 1]

    ds = PreTokenizedDataset(input_ids, attention_mask, labels)
    assert len(ds) == 2

    item0 = ds[0]
    assert item0["input_ids"] == [1, 2, 3]
    assert item0["attention_mask"] == [1, 1, 1]
    assert item0["label"] == 0


def test_dynamic_batch_collator_pads_to_batch_max():
    # Batch with max length = 5
    batch = [
        {"input_ids": [10, 20], "attention_mask": [1, 1], "label": 2},
        {"input_ids": [10, 20, 30, 40, 50], "attention_mask": [1, 1, 1, 1, 1], "label": 5},
        {"input_ids": [10, 20, 30], "attention_mask": [1, 1, 1], "label": 1},
    ]

    collator = create_dynamic_collator(pad_token_id=0, max_length=256)
    collated = collator(batch)

    # Dynamic length MUST be exactly 5 (the batch maximum), NOT 256!
    assert collated["input_ids"].shape == (3, 5)
    assert collated["attention_mask"].shape == (3, 5)
    assert collated["label"].shape == (3,)

    # Verify padding
    # First item was length 2, so indices 2..4 should be 0
    assert torch.equal(collated["input_ids"][0], torch.tensor([10, 20, 0, 0, 0]))
    assert torch.equal(collated["attention_mask"][0], torch.tensor([1, 1, 0, 0, 0]))

    # Second item was length 5, so no padding
    assert torch.equal(collated["input_ids"][1], torch.tensor([10, 20, 30, 40, 50]))
    assert torch.equal(collated["attention_mask"][1], torch.tensor([1, 1, 1, 1, 1]))


def test_dynamic_batch_collator_caps_at_global_max():
    # Batch with item length 10, but global max_length is 4
    batch = [
        {"input_ids": list(range(10)), "attention_mask": [1] * 10, "label": 0},
    ]

    collator = create_dynamic_collator(pad_token_id=0, max_length=4)
    collated = collator(batch)

    assert collated["input_ids"].shape == (1, 4)
    assert collated["attention_mask"].shape == (1, 4)
