"""High-throughput Pre-tokenized Dataset and Dynamic Batch Collator for Transformers."""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase


class PreTokenizedDataset(Dataset):
    """Memory-resident dataset holding pre-tokenized sequences for zero CPU overhead during training."""

    def __init__(
        self,
        input_ids: List[List[int]],
        attention_mask: List[List[int]],
        labels: Optional[Union[List[int], np.ndarray]] = None,
    ):
        assert len(input_ids) == len(attention_mask), "input_ids and attention_mask must have matching length"
        if labels is not None:
            assert len(labels) == len(input_ids), "labels must match input_ids length"

        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
        }
        if self.labels is not None:
            item["label"] = int(self.labels[idx])
        return item


def pre_tokenize_texts(
    texts: List[str],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = 256,
    batch_size: int = 2000,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Tokenize full corpus upfront in fast C++/Rust batches with zero padding.

    Pads nothing during pre-tokenization so memory usage remains minimal (<15 MB for 56k texts).
    Padding is handled dynamically per batch during training.
    """
    all_input_ids: List[List[int]] = []
    all_attention_mask: List[List[int]] = []

    for i in range(0, len(texts), batch_size):
        chunk = [str(t) for t in texts[i : i + batch_size]]
        encoded = tokenizer(
            chunk,
            truncation=True,
            max_length=max_length,
            padding=False,
            add_special_tokens=True,
        )
        all_input_ids.extend(encoded["input_ids"])
        all_attention_mask.extend(encoded["attention_mask"])

    return all_input_ids, all_attention_mask


def create_dynamic_collator(
    pad_token_id: int = 0,
    max_length: int = 256,
) -> Callable[[List[Dict[str, Any]]], Dict[str, torch.Tensor]]:
    """Build a collate_fn that dynamically pads each batch only to its local maximum length.

    This avoids computing quadratic attention ($O(L^2)$) on static padding tokens up to 256
    when the longest passage in the batch is e.g. only 110 tokens.
    """

    def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # 1. Determine local batch max length capped at global max_length
        batch_lens = [len(x["input_ids"]) for x in batch]
        local_max = min(max_length, max(batch_lens))

        # 2. Allocate padded batch tensors
        b_size = len(batch)
        padded_input_ids = torch.full((b_size, local_max), pad_token_id, dtype=torch.long)
        padded_attention_mask = torch.zeros((b_size, local_max), dtype=torch.long)

        has_labels = "label" in batch[0]
        labels_list: List[int] = []

        for idx, item in enumerate(batch):
            seq_len = min(len(item["input_ids"]), local_max)
            padded_input_ids[idx, :seq_len] = torch.tensor(item["input_ids"][:seq_len], dtype=torch.long)
            padded_attention_mask[idx, :seq_len] = torch.tensor(item["attention_mask"][:seq_len], dtype=torch.long)
            if has_labels:
                labels_list.append(item["label"])

        out = {
            "input_ids": padded_input_ids,
            "attention_mask": padded_attention_mask,
        }
        if has_labels:
            out["label"] = torch.tensor(labels_list, dtype=torch.long)

        return out

    return collate_fn
