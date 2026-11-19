"""Two-Stage trainer for PairwiseCrossEncoder (Stage 1: Open Pool pairs, Stage 2: Fold Train pairs)."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

from src.diagnostics import log_mlflow, report
from src.features.prompt_clustering import cluster_test_prompts
from src.labels import LABEL_TO_ID
from src.models.pairwise_cross_encoder import (
    PairwiseCrossEncoder,
    SamePromptPairDataset,
    build_eval_pairs,
    build_train_pairs,
    load_open_pool_multi_prompt_rows,
    make_pair_collate,
)


def _amp_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def _build_scheduler(opt, total_steps: int):
    warmup = max(1, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(1, total_steps - warmup)
        return max(0.05, 0.5 * (1.0 + np.cos(np.pi * prog)))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def train_epoch(model, loader, opt, sched, grad_accum: int, device: str, desc: str) -> float:
    model.train()
    opt.zero_grad()
    tot = 0.0
    amp_dt = _amp_dtype()
    pbar = tqdm(enumerate(loader, 1), total=len(loader), desc=desc, mininterval=5.0)
    for step, (ids, mask, sa, sb, ya, yb, sm, _, _) in pbar:
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device == "cuda"):
            la, lb, ls = model(ids.to(device), mask.to(device), sa.to(device), sb.to(device))
            loss = (
                0.5 * F.cross_entropy(la.float(), ya.to(device), label_smoothing=0.05)
                + 0.5 * F.cross_entropy(lb.float(), yb.to(device), label_smoothing=0.05)
                + 0.4 * F.binary_cross_entropy_with_logits(ls.float(), sm.to(device))
            )
        (loss / grad_accum).backward()
        tot += float(loss.item())
        if step % grad_accum == 0 or step == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        if step % 50 == 0:
            pbar.set_postfix(loss=f"{tot / step:.3f}")
    return tot / max(len(loader), 1)


@torch.no_grad()
def infer_pairs(model, loader, val_idx: np.ndarray, y_all: np.ndarray, device: str):
    model.eval()
    pos_map = {int(orig): p for p, orig in enumerate(val_idx)}
    n_val = len(val_idx)
    logits_sum = np.zeros((n_val, 18), dtype=np.float64)
    counts = np.zeros(n_val, dtype=np.float64)
    same_preds, same_trues = [], []
    amp_dt = _amp_dtype()

    for ids, mask, sa, sb, _, _, sm, ia, ib in loader:
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=device == "cuda"):
            la, lb, ls = model(ids.to(device), mask.to(device), sa.to(device), sb.to(device))
        la_np = la.float().cpu().numpy()
        lb_np = lb.float().cpu().numpy()
        ps_np = torch.sigmoid(ls.float()).cpu().numpy()
        for k in range(len(ia)):
            pa, pb = pos_map[int(ia[k])], pos_map[int(ib[k])]
            logits_sum[pa] += la_np[k]
            counts[pa] += 1.0
            if int(ia[k]) != int(ib[k]):
                logits_sum[pb] += lb_np[k]
                counts[pb] += 1.0
                same_preds.append(float(ps_np[k]))
                same_trues.append(float(sm[k].item()))

    avg_logits = logits_sum / np.maximum(counts[:, None], 1.0)
    shifted = avg_logits - avg_logits.max(axis=1, keepdims=True)
    lp = (shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))).astype(np.float32)
    probs = np.exp(lp)
    ba = balanced_accuracy_score(y_all[val_idx], probs.argmax(1)) * 100
    auc = roc_auc_score(same_trues, same_preds) * 100 if len(set(same_trues)) > 1 else 0.0
    return probs, lp, ba, auc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="answerdotai/ModernBERT-base")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--stage1-pairs", type=int, default=50000)
    ap.add_argument("--min-style-score", type=float, default=0.28)
    ap.add_argument("--stage1-epochs", type=int, default=1)
    ap.add_argument("--stage2-pairs-per-prompt", type=int, default=60)
    ap.add_argument("--stage2-epochs", type=int, default=4)
    ap.add_argument("--eval-partners", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-half", type=int, default=190)
    ap.add_argument("--lr1", type=float, default=3e-5)
    ap.add_argument("--lr2", type=float, default=2e-5)
    ap.add_argument("--tag", default="cross_modernbert")
    ap.add_argument("--save-stage1", default=None)
    ap.add_argument("--load-stage1", default=None)
    ap.add_argument("--grad-ckpt", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(42 + a.fold)
    np.random.seed(42 + a.fold)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv("data/raw/train.csv")
    texts = df["text"].astype(str).values
    prompts = df["prompt_id"].values
    y_all = df["model"].map(LABEL_TO_ID).values

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, val_idx = list(sgkf.split(df, y_all, groups=prompts))[a.fold]
    val_clust = cluster_test_prompts(texts[val_idx], cap=18, thr=0.035)

    tok = AutoTokenizer.from_pretrained(a.model)
    collate = make_pair_collate(tok, max_half=a.max_half)
    model = PairwiseCrossEncoder(a.model).to(device)
    if a.grad_ckpt and hasattr(model.backbone, "gradient_checkpointing_enable"):
        model.backbone.gradient_checkpointing_enable()

    if a.load_stage1:
        model.load_state_dict(torch.load(a.load_stage1, map_location=device, weights_only=True), strict=False)
        print(f"Loaded Stage 1 checkpoint from {a.load_stage1}")
    elif a.stage1_pairs > 0 and a.stage1_epochs > 0:
        op_texts, op_y, op_groups = load_open_pool_multi_prompt_rows(min_style=a.min_style_score)
        op_pairs = build_train_pairs(
            np.arange(len(op_y)),
            op_groups,
            op_y,
            pairs_per_group=8,
            max_total_pairs=a.stage1_pairs,
            seed=42,
        )
        print(f"Stage 1: {len(op_pairs)} Open Pool same-prompt pairs ({len(op_y)} rows, style>={a.min_style_score})")
        op_loader = DataLoader(
            SamePromptPairDataset(op_texts, op_y, op_pairs),
            batch_size=a.batch_size,
            shuffle=True,
            collate_fn=collate,
        )
        steps1 = max(1, (len(op_loader) + a.grad_accum - 1) // a.grad_accum) * a.stage1_epochs
        opt1 = torch.optim.AdamW(model.parameters(), lr=a.lr1, weight_decay=0.02)
        sch1 = _build_scheduler(opt1, steps1)
        for ep in range(1, a.stage1_epochs + 1):
            loss1 = train_epoch(model, op_loader, opt1, sch1, a.grad_accum, device, f"S1 ep{ep}")
            print(f"  Stage 1 ep{ep}: loss={loss1:.4f} elapsed={time.time() - t0:.0f}s")
        if a.save_stage1:
            Path(a.save_stage1).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), a.save_stage1)
            print(f"Saved Stage 1 checkpoint to {a.save_stage1}")

    if a.stage2_epochs <= 0:
        return

    tr_pairs = build_train_pairs(tr_idx, prompts, y_all, pairs_per_group=a.stage2_pairs_per_prompt, seed=100 + a.fold)
    va_pairs = build_eval_pairs(val_idx, val_clust, max_partners=a.eval_partners, seed=42)
    print(f"Stage 2 Fold {a.fold}: train_pairs={len(tr_pairs)}, val_pairs={len(va_pairs)}")

    tr_loader = DataLoader(
        SamePromptPairDataset(texts, y_all, tr_pairs),
        batch_size=a.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    va_loader = DataLoader(
        SamePromptPairDataset(texts, y_all, va_pairs),
        batch_size=a.batch_size * 2,
        shuffle=False,
        collate_fn=collate,
    )

    steps2 = max(1, (len(tr_loader) + a.grad_accum - 1) // a.grad_accum) * a.stage2_epochs
    opt2 = torch.optim.AdamW(model.parameters(), lr=a.lr2, weight_decay=0.02)
    sch2 = _build_scheduler(opt2, steps2)

    best_ba = -1.0
    best_p, best_lp, best_auc = None, None, 0.0
    for ep in range(1, a.stage2_epochs + 1):
        loss2 = train_epoch(model, tr_loader, opt2, sch2, a.grad_accum, device, f"S2 f{a.fold} ep{ep}")
        probs, lp, ba, auc = infer_pairs(model, va_loader, val_idx, y_all, device)
        print(f"  Fold {a.fold} ep{ep}: loss={loss2:.4f} | BA={ba:.2f}% | same_family AUC={auc:.2f}% | {time.time() - t0:.0f}s")
        if ba > best_ba:
            best_ba, best_p, best_lp, best_auc = ba, probs, lp, auc
            Path("artifacts/models").mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), f"artifacts/models/{a.tag}_fold{a.fold}.pt")

    rep = report(f"{a.tag}_f{a.fold}/pairwise", y_all[val_idx], best_p, groups=prompts[val_idx], params=vars(a))
    log_mlflow(f"{a.tag}_f{a.fold}_pairwise", {"same_family_auc": best_auc, **vars(a)}, rep)
    Path("artifacts/features").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        f"artifacts/features/{a.tag}_fold{a.fold}_preds.npz",
        val_idx=val_idx,
        P_val=best_p.astype(np.float32),
        lp_val=best_lp.astype(np.float32),
        same_auc=np.float32(best_auc),
    )


if __name__ == "__main__":
    main()
