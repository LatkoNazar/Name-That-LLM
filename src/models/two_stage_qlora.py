import math
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler
from transformers import AutoConfig, AutoModel, BitsAndBytesConfig

from src.labels import FAMILY_MEMBERS, ID_TO_LABEL, LAB_OF, LABEL_TO_ID

FAMS = sorted(FAMILY_MEMBERS.keys())
CLASS_TO_FAM = [FAMS.index(LAB_OF[ID_TO_LABEL[i]]) for i in range(18)]


def _compute_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class LoRALinear(nn.Module):
    """Lightweight 4-bit compatible LoRA wrapper for frozen Linear / Linear4bit layers."""

    def __init__(self, base: nn.Module, r: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        in_f = base.in_features
        out_f = base.out_features
        dev = next(base.parameters()).device
        dt = _compute_dtype()
        self.A = nn.Parameter(torch.randn(in_f, r, dtype=dt, device=dev) * (1.0 / math.sqrt(r)))
        self.B = nn.Parameter(torch.zeros(r, out_f, dtype=dt, device=dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (x.to(self.A.dtype) @ self.A @ self.B) * self.scale
        return out + delta.to(out.dtype)


class MultiDepthPromptContrastiveQLoRA(nn.Module):
    """4-bit QLoRA decoder truncated to syntactic depth with attention pooling and DA-MTL heads."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-4B",
        n_layers: int = 18,
        tap_layers: Tuple[int, ...] = (6, 8, 10, 12, 16, 17),
        r: int = 16,
        alpha: int = 32,
        proj_dim: int = 256,
        quant4: bool = True,
        grad_ckpt: bool = True,
    ):
        super().__init__()
        cfg = AutoConfig.from_pretrained(model_name)
        text_cfg = getattr(cfg, "text_config", cfg)
        text_cfg.num_hidden_layers = int(n_layers)
        if getattr(text_cfg, "layer_types", None):
            text_cfg.layer_types = text_cfg.layer_types[: int(n_layers)]
        if hasattr(cfg, "text_config"):
            cfg.text_config = text_cfg
        dt = _compute_dtype()
        if quant4:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dt,
            )
            self.backbone = AutoModel.from_pretrained(
                model_name,
                config=cfg,
                quantization_config=bnb,
                device_map={"": 0},
            )
        else:
            self.backbone = AutoModel.from_pretrained(
                model_name,
                config=cfg,
                dtype=dt,
            ).to("cuda")
        if grad_ckpt and hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()
        if grad_ckpt and hasattr(self.backbone, "enable_input_require_grads"):
            self.backbone.enable_input_require_grads()

        for p in self.backbone.parameters():
            p.requires_grad = False

        lm = getattr(self.backbone, "language_model", self.backbone)
        if hasattr(lm, "layers"):
            start_lora = min(4, n_layers - 1)
            for li in range(start_lora, n_layers):
                layer = lm.layers[li]
                for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    if hasattr(layer.self_attn, attr):
                        lin = getattr(layer.self_attn, attr)
                        setattr(layer.self_attn, attr, LoRALinear(lin, r=r, alpha=alpha))
            actual_layers = n_layers
        elif hasattr(self.backbone, "encoder") and hasattr(self.backbone.encoder, "layer"):
            enc_layers = self.backbone.encoder.layer
            actual_layers = len(enc_layers)
            for li in range(max(0, actual_layers // 2), actual_layers):
                for p in enc_layers[li].parameters():
                    p.requires_grad = True
        else:
            for p in self.backbone.parameters():
                p.requires_grad = True
            actual_layers = getattr(text_cfg, "num_hidden_layers", n_layers)

        self.tap_layers = tuple(l for l in tap_layers if l <= actual_layers) or (actual_layers,)
        h = text_cfg.hidden_size
        dev = next(self.backbone.parameters()).device
        self.layer_weights = nn.Parameter(torch.zeros(len(self.tap_layers), device=dev))
        self.attn_q = nn.Linear(h, 1, bias=False, device=dev)
        self.norm = nn.LayerNorm(h, device=dev)
        self.proj = nn.Sequential(
            nn.Linear(h * 2, proj_dim, device=dev),
            nn.GELU(),
            nn.LayerNorm(proj_dim, device=dev),
        )
        self.drop = nn.Dropout(0.15)
        self.head_model = nn.Linear(h * 2, 18, device=dev)
        self.head_fam = nn.Linear(h * 2, len(FAMS), device=dev)

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        lm = getattr(self.backbone, "language_model", self.backbone)
        out = lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )
        hs = out.hidden_states
        w = torch.softmax(self.layer_weights, dim=0)
        mix = sum(w[i] * hs[l].float() for i, l in enumerate(self.tap_layers))
        mask = attention_mask.clone()
        if mask.shape[1] > 1:
            mask[:, 0] = 0
        attn_logits = self.attn_q(mix).squeeze(-1).masked_fill(mask == 0, -1e9)
        attn_w = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
        attn_pool = (mix * attn_w).sum(dim=1)
        m_f = mask.unsqueeze(-1).float()
        mean_pool = (mix * m_f).sum(dim=1) / torch.clamp(m_f.sum(dim=1), min=1.0)
        feat = torch.cat([self.norm(attn_pool), self.norm(mean_pool)], dim=-1)
        z = F.normalize(self.proj(feat), dim=-1)
        return feat, z

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat, z = self.encode(input_ids, attention_mask)
        feat_d = self.drop(feat)
        return self.head_model(feat_d), self.head_fam(feat_d), z, feat

    def lora_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if ".A" in k or ".B" in k or not k.startswith("backbone.")}


def supcon_loss(
    z: torch.Tensor,
    y: torch.Tensor,
    prompt_ids: Optional[torch.Tensor] = None,
    temp: float = 0.1,
) -> torch.Tensor:
    """Prompt-hardened supervised contrastive loss pulling same-model pairs and pushing same-prompt negatives."""
    n = z.shape[0]
    if n < 2:
        return z.new_tensor(0.0)
    sim = (z @ z.T) / temp
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)

    same_y = (y.unsqueeze(0) == y.unsqueeze(1)) & (~eye)
    valid = same_y.any(dim=1)
    if not valid.any():
        return z.new_tensor(0.0)

    if prompt_ids is not None:
        same_p_neg = (prompt_ids.unsqueeze(0) == prompt_ids.unsqueeze(1)) & (~same_y) & (~eye)
        weight_neg = torch.where(same_p_neg, 2.0, 1.0)
        exp_sim = torch.exp(sim - sim.max(dim=1, keepdim=True).values.detach()) * (~eye).float()
        denom = (exp_sim * weight_neg).sum(dim=1, keepdim=True) + 1e-12
        log_prob = (sim - sim.max(dim=1, keepdim=True).values.detach()) - torch.log(denom)
    else:
        log_prob = F.log_softmax(sim, dim=1)

    mean_log_pos = (same_y.float() * log_prob).sum(dim=1) / torch.clamp(same_y.float().sum(dim=1), min=1.0)
    return -mean_log_pos[valid].mean()


class PromptTextDataset(Dataset):
    """Dataset holding text passages, 18-class labels, 6-family labels, and integer prompt codes."""

    def __init__(self, texts: Iterable[str], y: np.ndarray, prompt_codes: np.ndarray):
        self.texts = [str(t) for t in texts]
        self.y = np.asarray(y, dtype=np.int64)
        self.fam = np.asarray([CLASS_TO_FAM[int(c)] for c in self.y], dtype=np.int64)
        self.p = np.asarray(prompt_codes, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Tuple[str, int, int, int]:
        return self.texts[idx], int(self.y[idx]), int(self.fam[idx]), int(self.p[idx])


class PromptGroupedBatchSampler(Sampler[List[int]]):
    """Yields batches grouped by prompt so gradient accumulation steps compare different models on the same prompt."""

    def __init__(self, prompt_codes: np.ndarray, batch_size: int = 2, seed: int = 42):
        self.prompt_codes = np.asarray(prompt_codes)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        groups: Dict[int, List[int]] = {}
        for idx, p in enumerate(self.prompt_codes):
            groups.setdefault(int(p), []).append(idx)
        self.groups = list(groups.values())

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        order: List[int] = []
        g_idx = rng.permutation(len(self.groups))
        for gi in g_idx:
            g = list(self.groups[gi])
            rng.shuffle(g)
            order.extend(g)
        for i in range(0, len(order), self.batch_size):
            yield order[i : i + self.batch_size]

    def __len__(self) -> int:
        return (len(self.prompt_codes) + self.batch_size - 1) // self.batch_size


def sample_clean_open_pool(
    rows_per_class: int = 400,
    min_style_score: float = 0.40,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a balanced, leak-free, high-style subset from Open Pool prioritizing multi-model prompt groups."""
    t = pq.read_table(
        "data/external/ntl_open_pool.parquet",
        columns=["text", "model", "prompt_group", "style_score", "flag_near_train_prompt", "flag_train_prompt_regen", "n_words"],
    ).to_pandas()
    mask = (
        (~t["flag_near_train_prompt"].fillna(False))
        & (~t["flag_train_prompt_regen"].fillna(False))
        & (t["n_words"] >= 40)
        & (t["style_score"] >= min_style_score)
    )
    t = t[mask].copy()
    g_n = t.groupby("prompt_group")["model"].transform("nunique")
    t["multi_model"] = (g_n >= 2).astype(int)
    t = t.sort_values(["multi_model", "style_score"], ascending=[False, False])
    parts = []
    for _, grp in t.groupby("model"):
        pool = grp.head(max(rows_per_class * 2, rows_per_class))
        parts.append(pool.sample(n=min(rows_per_class, len(pool)), random_state=seed))
    sub = pd.concat(parts, ignore_index=True)
    p_codes, _ = pd.factorize(sub["prompt_group"].astype(str))
    return (
        sub["text"].astype(str).values,
        sub["model"].map(LABEL_TO_ID).values,
        p_codes.astype(np.int64),
    )
