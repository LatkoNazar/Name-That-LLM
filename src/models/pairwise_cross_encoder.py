"""Pairwise Cross-Encoder comparing two passages from the same prompt side-by-side."""

import gc
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import AutoModel

from src.labels import ID_TO_LABEL, LABEL_TO_ID, LAB_OF

HARD_CONFUSION_PAIRS = frozenset(
    {
        ("claude-fable-5", "glm-5.3"),
        ("claude-fable-5", "glm-5.3-flash"),
        ("glm-5.3", "glm-5.3-flash"),
        ("gpt-5.6-sol", "gpt-5.6-luna"),
        ("gpt-5.6-sol", "gpt-5.6-terra"),
        ("gpt-5.6-luna", "gpt-5.6-terra"),
        ("gemini-3.6-flash", "gemini-3.7-flash"),
        ("gemini-3.7-flash", "gemini-3.8-flash"),
        ("gemini-3.6-flash", "gemini-3.8-flash"),
        ("kimi-k3", "gpt-5.5"),
        ("claude-opus-4-8", "claude-sonnet-5"),
        ("claude-opus-4-6", "claude-sonnet-5"),
    }
)


class PairwiseCrossEncoder(nn.Module):
    """Cross-Encoder over [CLS] Text A [SEP] Text B [SEP] predicting class_A, class_B, and same_family."""

    def __init__(
        self,
        model_name: str = "answerdotai/ModernBERT-base",
        n_classes: int = 18,
        dropout: float = 0.15,
        local_files_only: bool = False,
    ):
        super().__init__()
        self.model_name = model_name
        self.backbone = AutoModel.from_pretrained(
            model_name,
            dtype=torch.float32,
            local_files_only=local_files_only,
        )
        h = self.backbone.config.hidden_size
        self.drop = nn.Dropout(dropout)
        self.head_a = nn.Linear(h * 2, n_classes)
        self.head_b = nn.Linear(h * 2, n_classes)
        self.head_same = nn.Linear(h * 3, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        seg_a_mask: torch.Tensor,
        seg_b_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hs = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls = hs[:, 0]
        ma = seg_a_mask.unsqueeze(-1).float()
        mb = seg_b_mask.unsqueeze(-1).float()
        pa = (hs * ma).sum(dim=1) / torch.clamp(ma.sum(dim=1), min=1.0)
        pb = (hs * mb).sum(dim=1) / torch.clamp(mb.sum(dim=1), min=1.0)
        fa = self.drop(torch.cat([pa, pa - pb], dim=-1))
        fb = self.drop(torch.cat([pb, pb - pa], dim=-1))
        diff = torch.sqrt((pa - pb) ** 2 + 1e-6)
        fs = self.drop(torch.cat([cls, diff, pa * pb], dim=-1))
        return self.head_a(fa), self.head_b(fb), self.head_same(fs).squeeze(-1)


class SamePromptPairDataset(Dataset):
    """Dataset of directed same-prompt passage pairs (i, j) with class labels and same-family flag."""

    def __init__(self, texts: Sequence[str], y: np.ndarray, pairs: Sequence[Tuple[int, int]]):
        self.texts = texts
        self.y = np.asarray(y, dtype=np.int64)
        self.pairs = list(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        i, j = self.pairs[idx]
        yi, yj = int(self.y[i]), int(self.y[j])
        same = 1.0 if LAB_OF[ID_TO_LABEL[yi]] == LAB_OF[ID_TO_LABEL[yj]] else 0.0
        return str(self.texts[i]), str(self.texts[j]), yi, yj, same, i, j


def build_train_pairs(
    indices: Sequence[int],
    groups: Sequence,
    y: np.ndarray,
    pairs_per_group: int = 50,
    max_total_pairs: Optional[int] = None,
    seed: int = 42,
) -> List[Tuple[int, int]]:
    """Sample directed same-prompt pairs oversampling same-family and hard confusion pairs."""
    rng = np.random.default_rng(seed)
    by_g: Dict = {}
    for idx in indices:
        by_g.setdefault(groups[idx], []).append(int(idx))

    pairs: List[Tuple[int, int]] = []
    for members in by_g.values():
        if len(members) < 2:
            continue
        cand: List[Tuple[int, int]] = []
        weights: List[float] = []
        for a_i, i in enumerate(members):
            mi = ID_TO_LABEL[int(y[i])]
            for b_i, j in enumerate(members):
                if a_i == b_i:
                    continue
                mj = ID_TO_LABEL[int(y[j])]
                w = 1.0
                if LAB_OF[mi] == LAB_OF[mj]:
                    w = 2.0
                if (mi, mj) in HARD_CONFUSION_PAIRS or (mj, mi) in HARD_CONFUSION_PAIRS:
                    w = 4.0
                cand.append((i, j))
                weights.append(w)
        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr /= w_arr.sum()
        k = min(pairs_per_group, len(cand))
        for c in rng.choice(len(cand), size=k, replace=False, p=w_arr):
            pairs.append(cand[int(c)])

    if max_total_pairs is not None and len(pairs) > max_total_pairs:
        pick = rng.choice(len(pairs), size=max_total_pairs, replace=False)
        pairs = [pairs[int(k)] for k in pick]
    return pairs


def build_eval_pairs(
    indices: Sequence[int],
    groups: Sequence,
    max_partners: int = 6,
    seed: int = 42,
) -> List[Tuple[int, int]]:
    """Build directed evaluation pairs within each test/validation prompt cluster (works for k>=2)."""
    rng = np.random.default_rng(seed)
    by_g: Dict = {}
    for pos, idx in enumerate(indices):
        by_g.setdefault(groups[pos], []).append(int(idx))

    pairs: List[Tuple[int, int]] = []
    for members in by_g.values():
        if len(members) < 2:
            pairs.append((members[0], members[0]))
            continue
        for i in members:
            others = [j for j in members if j != i]
            if len(others) > max_partners:
                others = [int(x) for x in rng.choice(others, size=max_partners, replace=False)]
            for j in others:
                pairs.append((i, j))
    return pairs


def make_pair_collate(tokenizer, max_half: int = 190):
    """Build a batch collator packing [CLS] Text A [SEP] Text B [SEP] with segment masks."""
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id

    def collate(batch):
        ids_list, mask_list, seg_a_list, seg_b_list = [], [], [], []
        ya, yb, same, idx_a, idx_b = [], [], [], [], []
        for ta, tb, y1, y2, sm, i, j in batch:
            ea = tokenizer.encode(ta, add_special_tokens=False)[:max_half]
            eb = tokenizer.encode(tb, add_special_tokens=False)[:max_half]
            seq = [cls_id] + ea + [sep_id] + eb + [sep_id]
            sa = [0] + [1] * len(ea) + [0] + [0] * len(eb) + [0]
            sb = [0] + [0] * len(ea) + [0] + [1] * len(eb) + [0]
            ids_list.append(seq)
            mask_list.append([1] * len(seq))
            seg_a_list.append(sa)
            seg_b_list.append(sb)
            ya.append(y1)
            yb.append(y2)
            same.append(sm)
            idx_a.append(i)
            idx_b.append(j)
        ml = max(len(s) for s in ids_list)
        pad = lambda lst, val: [s + [val] * (ml - len(s)) for s in lst]
        return (
            torch.tensor(pad(ids_list, pad_id), dtype=torch.long),
            torch.tensor(pad(mask_list, 0), dtype=torch.long),
            torch.tensor(pad(seg_a_list, 0), dtype=torch.bool),
            torch.tensor(pad(seg_b_list, 0), dtype=torch.bool),
            torch.tensor(ya, dtype=torch.long),
            torch.tensor(yb, dtype=torch.long),
            torch.tensor(same, dtype=torch.float32),
            np.asarray(idx_a, dtype=np.int64),
            np.asarray(idx_b, dtype=np.int64),
        )

    return collate


def load_open_pool_multi_prompt_rows(
    parquet_path: str = "data/external/ntl_open_pool.parquet",
    min_style: float = 0.28,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load leak-free Open Pool rows belonging to multi-model prompt_groups for Stage 1 pair training."""
    meta = pq.read_table(
        parquet_path,
        columns=["prompt_group", "model", "style_score", "n_words", "flag_near_train_prompt", "flag_train_prompt_regen"],
    ).to_pandas()
    mask = (
        (~meta["flag_near_train_prompt"])
        & (~meta["flag_train_prompt_regen"])
        & (meta["n_words"] >= 40)
        & (meta["style_score"] >= min_style)
        & (meta["model"].isin(LABEL_TO_ID))
    )
    meta = meta[mask].copy()
    g_counts = meta.groupby("prompt_group")["model"].nunique()
    valid_groups = set(g_counts[g_counts >= 2].index)
    keep_idx = np.sort(meta[meta["prompt_group"].isin(valid_groups)].index.to_numpy())
    del meta, g_counts
    gc.collect()

    tbl = pq.read_table(parquet_path, columns=["prompt_group", "model", "text"])
    sub = tbl.take(keep_idx).to_pandas()
    del tbl
    gc.collect()
    return (
        sub["text"].astype(str).to_numpy(),
        sub["model"].map(LABEL_TO_ID).to_numpy(dtype=np.int64),
        sub["prompt_group"].astype(str).to_numpy(),
    )
