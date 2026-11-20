"""CPU k2-regime sweep over cached OOF components.

Replicates the prod_clean14 inference path offline:
  weighted/per-class log-linear blend -> OQM arbiter -> confusion-group spec
  reweighting -> global Sinkhorn -> optional per-prompt hard assignment.

Evaluates under a realistic k~2 protocol: draw 2 rows per prompt
(optional singleton fraction), apply the same blend + batch Sinkhorn
on the drawn subset, score balanced accuracy.
"""

import argparse
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from src.labels import LABEL_TO_ID, FAMILY_MEMBERS
from src.models.ensemble.multimodal_blend import (
    CONFUSION_GROUP_SPECS,
    DEFAULT_COMPONENT_WEIGHTS,
    MultimodalEnsembleBlend,
    fit_class_weights,
)

COMP_ORDER = list(DEFAULT_COMPONENT_WEIGHTS)
SPECMAP = {t: list(m) for t, m in CONFUSION_GROUP_SPECS}


def load_oof():
    df = pd.read_csv("data/raw/train.csv")
    y = df["model"].map(LABEL_TO_ID).values.astype(np.int64)
    groups = df["prompt_id"].values
    n = len(df)
    z = np.load("artifacts/features/oof5_full.npz")
    comps = {c[2:]: np.asarray(z[c], dtype=np.float64) for c in z.keys() if c.startswith("c_")}
    opz = np.load("artifacts/features/oof5_openpool_sparse.npz")
    comps["op18"] = np.asarray(opz["op18"], dtype=np.float64)
    if comps["op18"].min() >= 0:
        comps["op18"] = np.log(np.clip(comps["op18"], 1e-12, 1.0))
    for tag in ("cross_modernbert", "cross_deberta"):
        lp = np.zeros((n, 18))
        for fold in range(5):
            cz = np.load(f"artifacts/features/{tag}_fold{fold}_preds.npz")
            lp[cz["val_idx"]] = cz["lp_val"]
        comps[tag] = lp
    oqm = np.asarray(z["qoqm_c"], dtype=np.float64)
    sz = np.load("artifacts/features/oof5_5specs.npz")
    specs = {k: np.asarray(sz[k], dtype=np.float64) for k in SPECMAP if k in sz}
    op_specs = {k[3:]: np.asarray(opz[k], dtype=np.float64) for k in opz.keys() if k.startswith("op_") and k != "op18"}
    return df, y, groups, comps, oqm, specs, op_specs


def make_blend(weights=None, class_weights=None, judge_w=0.20, spec_w=0.45,
               sink_w=0.45, sink_tau=1.8, op_spec_w=0.35):
    return MultimodalEnsembleBlend(
        weights=weights, class_weights=class_weights,
        judge_weight=judge_w, specialist_weight=spec_w,
        sinkhorn_weight=sink_w, sinkhorn_temperature=sink_tau,
        openpool_spec_weight=op_spec_w,
    )


def predict_unsunk(blend, comps, oqm, specs, op_specs, idx):
    """Everything except final sinkhorn: we call predict_proba with a no-op sinkhorn."""
    b = MultimodalEnsembleBlend(
        weights=blend.weights, class_weights=blend.class_weights,
        judge_weight=blend.judge_weight, specialist_weight=blend.specialist_weight,
        sinkhorn_weight=0.0, sinkhorn_temperature=1.0,
        openpool_spec_weight=blend.openpool_spec_weight,
    )
    return b.predict_proba(
        {k: v[idx] for k, v in comps.items()},
        claude_vs_glm=None,
        openai_qwen_kimi=oqm[idx],
        specialist_probs={k: v[idx] for k, v in specs.items()},
        openpool_specialist_probs={k: v[idx] for k, v in op_specs.items()},
    )


def sinkhorn_balance(P, weight, tau, iters=50):
    from src.models.ensemble.sinkhorn import SinkhornBalancer
    return SinkhornBalancer(max_iter=iters, blend_weight=weight, temperature=tau).balance(P)


def hard_assign(P, idx_groups):
    """Per-prompt-cluster Hungarian: distinct model per row maximizing joint prob."""
    pred = P.argmax(1).copy()
    for g in np.unique(idx_groups):
        rows = np.where(idx_groups == g)[0]
        if len(rows) < 2:
            continue
        cost = -np.log(np.clip(P[rows], 1e-12, 1))
        r, c = linear_sum_assignment(cost)
        pred[rows[r]] = c
    return pred


def k2_eval(P_unsunk_fn, y, groups, n_draws=30, singleton_frac=0.0,
            sink_w=0.45, sink_tau=1.8, hard=False, seed=999):
    rng = np.random.RandomState(seed)
    ug = np.unique(groups)
    scores = []
    for _ in range(n_draws):
        idxs, gidx = [], []
        for g in ug:
            rows = np.where(groups == g)[0]
            k = len(rows)
            take = 1 if (singleton_frac > 0 and rng.rand() < singleton_frac) else min(2, k)
            sel = rng.choice(rows, size=take, replace=False)
            idxs.extend(sel.tolist()); gidx.extend([g] * take)
        idx = np.asarray(idxs); gidx = np.asarray(gidx)
        P = P_unsunk_fn(idx)
        if sink_w > 0:
            P = sinkhorn_balance(P, sink_w, sink_tau)
        pred = hard_assign(P, gidx) if hard else P.argmax(1)
        scores.append(balanced_accuracy_score(y[idx], pred))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=30)
    ap.add_argument("--singleton", type=float, default=0.0)
    args = ap.parse_args()

    df, y, groups, comps, oqm, specs, op_specs = load_oof()
    n = len(df)
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, groups=groups))
    fold_id = np.zeros(n, int)
    for f, (_, va) in enumerate(splits):
        fold_id[va] = f

    def prod_blend_fn():
        """Fold-fitted per-class weights, like prod cls18 (no sinkhorn inside)."""
        blends = {}
        for f in range(5):
            tr_m = fold_id != f
            keys, w_mat = fit_class_weights({k: v[tr_m] for k, v in comps.items()}, y[tr_m], reg_delta=0.12)
            blends[f] = make_blend(class_weights=(keys, w_mat))
        def fn(idx):
            out = np.zeros((len(idx), 18))
            for f in range(5):
                m = fold_id[idx] == f
                if m.any():
                    out[m] = predict_unsunk(blends[f], comps, oqm, specs, op_specs, idx[m])
            return out
        return fn

    print("== prod-replica (fold class_weights, sinkhorn .45/1.8) ==")
    fn = prod_blend_fn()
    m, s = k2_eval(fn, y, groups, n_draws=args.draws, singleton_frac=args.singleton)
    print(f"  k2 BA = {m:.4f} ± {s:.4f}")


if __name__ == "__main__":
    main()
