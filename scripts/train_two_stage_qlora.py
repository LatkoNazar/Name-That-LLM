import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from src.diagnostics import log_mlflow, report
from src.features.distributions import fit_two_way_gaussian, score_two_way_gaussian
from src.labels import LABEL_TO_ID
from src.models.two_stage_qlora import (
    MultiDepthPromptContrastiveQLoRA,
    PromptGroupedBatchSampler,
    PromptTextDataset,
    sample_clean_open_pool,
    supcon_loss,
)

WEAK_CLASS_WEIGHTS = {
    "glm-5.3": 1.6,
    "glm-5.3-flash": 1.5,
    "claude-fable-5": 1.4,
    "kimi-k3": 1.3,
    "gpt-5.6-sol": 1.2,
}


def focal_weighted_ce(logits: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor = None, gamma: float = 0.0, ls: float = 0.05) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, weight=weight, reduction="none", label_smoothing=ls)
    if gamma > 0:
        pt = torch.softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
        ce = ((1.0 - pt) ** gamma) * ce
    return ce.mean()


def make_collate(tok, max_len: int):
    def collate(batch):
        txts = [b[0] for b in batch]
        ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
        fams = torch.tensor([b[2] for b in batch], dtype=torch.long)
        ps = torch.tensor([b[3] for b in batch], dtype=torch.long)
        enc = tok(txts, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"], ys, fams, ps

    return collate


def train_epoch(model, loader, opt, sched, grad_accum: int, supcon_w: float, fam_w: float, device: str, desc: str = "train", cls_w: torch.Tensor = None, focal_gamma: float = 0.0, fam_cls_w: torch.Tensor = None) -> float:
    model.train()
    opt.zero_grad()
    tot_loss = 0.0
    buf_z, buf_y, buf_p = [], [], []
    n_steps = len(loader)
    if fam_cls_w is None:
        from src.labels import FAMILY_MEMBERS
        fams_sorted = sorted(FAMILY_MEMBERS.keys())
        fam_cls_w = torch.tensor([18.0 / (6.0 * len(FAMILY_MEMBERS[f])) for f in fams_sorted], dtype=torch.float32, device=device)
    pbar = tqdm(enumerate(loader, 1), total=n_steps, desc=desc, mininterval=5.0)
    for step, (ids, mask, ys, fams, ps) in pbar:
        ids = ids.to(device)
        mask = mask.to(device)
        ys_d = ys.to(device)
        fams_d = fams.to(device)
        lg_m, lg_f, z, _ = model(ids, mask)
        loss_ce = focal_weighted_ce(lg_m, ys_d, weight=cls_w, gamma=focal_gamma, ls=0.05) + fam_w * F.cross_entropy(lg_f, fams_d, weight=fam_cls_w, label_smoothing=0.05)
        loss = loss_ce
        if supcon_w > 0 and len(buf_z) > 0:
            z_cat = torch.cat([*buf_z, z], dim=0)
            y_cat = torch.cat([*buf_y, ys_d], dim=0)
            p_cat = torch.cat([*buf_p, ps.to(device)], dim=0)
            loss = loss + supcon_w * supcon_loss(z_cat, y_cat, p_cat)
        (loss / grad_accum).backward()
        buf_z.append(z.detach())
        buf_y.append(ys_d.detach())
        buf_p.append(ps.to(device))
        if step % grad_accum == 0 or step == n_steps:
            buf_z, buf_y, buf_p = [], [], []
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            opt.zero_grad()
        tot_loss += float(loss_ce.item())
        if step % 20 == 0 or step == n_steps:
            pbar.set_postfix(loss=f"{tot_loss/step:.3f}")
    return tot_loss / max(n_steps, 1)


@torch.no_grad()
def infer(model, loader, device: str):
    model.eval()
    probs, feats = [], []
    for ids, mask, _, _, _ in loader:
        lg_m, _, _, ft = model(ids.to(device), mask.to(device))
        probs.append(torch.softmax(lg_m, dim=-1).cpu().numpy())
        feats.append(ft.cpu().numpy())
    return np.vstack(probs), np.vstack(feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--n-layers", type=int, default=18)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--stage1-rows", type=int, default=300, help="Open Pool rows per class (x18)")
    ap.add_argument("--min-style-score", type=float, default=0.40)
    ap.add_argument("--stage1-epochs", type=int, default=1)
    ap.add_argument("--stage2-epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--lr1", type=float, default=2e-4)
    ap.add_argument("--lr2", type=float, default=6e-5)
    ap.add_argument("--supcon-w", type=float, default=0.25)
    ap.add_argument("--fam-w", type=float, default=0.30)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--tag", default="qlora")
    ap.add_argument("--save-stage1", default=None)
    ap.add_argument("--load-stage1", default=None)
    ap.add_argument("--focal-gamma", type=float, default=0.0)
    ap.add_argument("--boost-weak", action="store_true")
    ap.add_argument("--subset-classes", default=None, help="Comma-separated model names for specialist training")
    a = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv("data/raw/train.csv")
    y_all = df["model"].map(LABEL_TO_ID).values
    prompts = df["prompt_id"].values
    p_codes_all, _ = pd.factorize(prompts)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, val_idx = list(sgkf.split(df, y_all, groups=prompts))[a.fold]

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    collate = make_collate(tok, a.max_len)

    model = MultiDepthPromptContrastiveQLoRA(
        model_name=a.model,
        n_layers=a.n_layers,
        quant4=not a.bf16,
        grad_ckpt=not a.no_grad_ckpt,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Loaded {a.model} ({a.n_layers} layers, 4-bit QLoRA), trainable params: {trainable:,}")

    cls_w = None
    if a.boost_weak:
        cw = np.ones(18, dtype=np.float32)
        for mname, wv in WEAK_CLASS_WEIGHTS.items():
            cw[LABEL_TO_ID[mname]] = wv
        cls_w = torch.tensor(cw, device=device)

    subset_ids = None
    if a.subset_classes:
        subset_ids = [LABEL_TO_ID[m.strip()] for m in a.subset_classes.split(",") if m.strip()]
        print(f"Specialist subset mode: {a.subset_classes} -> ids={subset_ids}")

    if a.load_stage1:
        sd = torch.load(a.load_stage1, map_location=device, weights_only=True)
        model.load_state_dict(sd, strict=False)
        print(f"Loaded Stage 1 adapter from {a.load_stage1}")
    elif a.stage1_rows > 0 and a.stage1_epochs > 0:
        op_txts, op_y, op_p = sample_clean_open_pool(a.stage1_rows, a.min_style_score)
        if subset_ids is not None:
            m_op = np.isin(op_y, subset_ids)
            op_txts, op_y, op_p = op_txts[m_op], op_y[m_op], op_p[m_op]
        print(f"Stage 1: {len(op_txts)} clean Open Pool rows (style>={a.min_style_score}), {a.stage1_epochs} epoch(s)")
        op_ds = PromptTextDataset(op_txts, op_y, op_p)
        op_samp = PromptGroupedBatchSampler(op_p, batch_size=a.batch_size, seed=42)
        op_loader = DataLoader(op_ds, batch_sampler=op_samp, collate_fn=collate)
        steps_ep = max(1, (len(op_loader) + a.grad_accum - 1) // a.grad_accum)
        opt1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr1, weight_decay=0.01)
        sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=steps_ep * a.stage1_epochs)
        for ep in range(1, a.stage1_epochs + 1):
            loss1 = train_epoch(model, op_loader, opt1, sch1, a.grad_accum, a.supcon_w, a.fam_w, device, desc=f"S1 ep{ep}", cls_w=cls_w, focal_gamma=a.focal_gamma)
            print(f"  Stage 1 Epoch {ep}: loss={loss1:.4f} elapsed={time.time()-t0:.0f}s")
        if a.save_stage1:
            Path(a.save_stage1).parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.lora_state_dict(), a.save_stage1)
            print(f"Saved Stage 1 adapter to {a.save_stage1}")
    if a.stage2_epochs <= 0:
        return

    tr_idx_fit = tr_idx[np.isin(y_all[tr_idx], subset_ids)] if subset_ids is not None else tr_idx
    tr_ds = PromptTextDataset(df["text"].values[tr_idx_fit], y_all[tr_idx_fit], p_codes_all[tr_idx_fit])
    tr_full_ds = PromptTextDataset(df["text"].values[tr_idx], y_all[tr_idx], p_codes_all[tr_idx])
    val_ds = PromptTextDataset(df["text"].values[val_idx], y_all[val_idx], p_codes_all[val_idx])
    tr_samp = PromptGroupedBatchSampler(p_codes_all[tr_idx_fit], batch_size=a.batch_size, seed=100 + a.fold)
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_samp, collate_fn=collate)
    tr_eval_loader = DataLoader(tr_full_ds, batch_size=8, shuffle=False, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, collate_fn=collate)

    steps_ep2 = max(1, (len(tr_loader) + a.grad_accum - 1) // a.grad_accum)
    opt2 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr2, weight_decay=0.02)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=steps_ep2 * a.stage2_epochs)

    best_ba = -1.0
    best_p_val, best_ft_val = None, None
    run_params = vars(a)
    print(f"Stage 2: fine-tuning on Fold {a.fold} Train ({len(tr_idx_fit)} rows, {a.stage2_epochs} epochs)")
    for ep in range(1, a.stage2_epochs + 1):
        loss2 = train_epoch(model, tr_loader, opt2, sch2, a.grad_accum, a.supcon_w, a.fam_w, device, desc=f"S2 ep{ep}", cls_w=cls_w, focal_gamma=a.focal_gamma)
        p_val, ft_val = infer(model, val_loader, device)
        print(f"  Stage 2 Epoch {ep}: loss={loss2:.4f} elapsed={time.time()-t0:.0f}s")
        if subset_ids is not None:
            from sklearn.metrics import balanced_accuracy_score
            vm = np.isin(y_all[val_idx], subset_ids)
            sub_p = p_val[vm][:, subset_ids]
            sub_pred = np.array([subset_ids[i] for i in sub_p.argmax(1)])
            ep_ba = float(balanced_accuracy_score(y_all[val_idx][vm], sub_pred))
            print(f"  [{a.tag}_f{a.fold}_ep{ep}/subset] BA={ep_ba*100:.2f}% (n={vm.sum()})")
        else:
            rep = report(f"{a.tag}_f{a.fold}_ep{ep}/singleton", y_all[val_idx], p_val, groups=prompts[val_idx], params=run_params)
            ep_ba = rep["ba"]
        if ep_ba > best_ba:
            best_ba = ep_ba
            best_p_val, best_ft_val = p_val, ft_val
            Path("artifacts/models").mkdir(parents=True, exist_ok=True)
            torch.save(model.lora_state_dict(), f"artifacts/models/{a.tag}_fold{a.fold}.pt")

    _, ft_tr = infer(model, tr_eval_loader, device)
    p_grp = best_p_val
    if subset_ids is None:
        prm = fit_two_way_gaussian(ft_tr, y_all[tr_idx], prompts[tr_idx], n_classes=18, d_max=128)
        lp_grp = score_two_way_gaussian(best_ft_val, prompts[val_idx], prm, T=2.5, iters=5, repel=True)
        p_grp = np.exp(lp_grp - lp_grp.max(1, keepdims=True))
        p_grp /= p_grp.sum(1, keepdims=True)
        rep_g = report(f"{a.tag}_f{a.fold}/grouped_wpca", y_all[val_idx], p_grp, groups=prompts[val_idx], params=run_params)
        log_mlflow(f"{a.tag}_f{a.fold}/grouped_wpca", run_params, rep_g)

    Path("artifacts/features").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        f"artifacts/features/{a.tag}_fold{a.fold}_preds.npz",
        P_val=best_p_val,
        P_grp=p_grp,
        tr_feats=ft_tr.astype(np.float16),
        val_feats=best_ft_val.astype(np.float16),
    )
    print(f"Peak VRAM: {torch.cuda.max_memory_allocated()/2**30:.2f} GB, Total time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
