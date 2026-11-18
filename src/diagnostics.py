import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, log_loss

from src.labels import FAMILY_MEMBERS, ID_TO_LABEL, LABEL_TO_ID, LAB_OF
from src.metrics import simulate_k2_balanced_accuracy

HISTORY = Path("reports/runs.jsonl")
FAMS = sorted(FAMILY_MEMBERS)


def _family_vec(ids):
    return np.array([FAMS.index(LAB_OF[ID_TO_LABEL[i]]) for i in ids])


def _family_probs(P):
    out = np.zeros((len(P), len(FAMS)))
    for fi, f in enumerate(FAMS):
        out[:, fi] = P[:, [LABEL_TO_ID[m] for m in FAMILY_MEMBERS[f]]].sum(1)
    return out


def analyze(y, P, groups=None):
    y = np.asarray(y)
    pred = P.argmax(1)
    n = P.shape[1]
    r = {"ba": balanced_accuracy_score(y, pred), "acc": float((pred == y).mean())}
    labels_present = np.unique(y)
    r["logloss"] = float(log_loss(y, np.clip(P, 1e-9, 1), labels=list(range(n))))
    r["top3"] = float(np.mean([y[i] in np.argsort(-P[i])[:3] for i in range(len(y))]))
    r["conf_mean"] = float(P.max(1).mean())
    r["conf_wrong"] = float(P.max(1)[pred != y].mean()) if (pred != y).any() else 0.0
    cm = confusion_matrix(y, pred, labels=list(range(n)))
    rec = cm.diagonal() / np.maximum(cm.sum(1), 1)
    r["recall"] = {ID_TO_LABEL[i]: float(rec[i]) for i in labels_present}
    fy, fp = _family_vec(y), _family_probs(P).argmax(1)
    r["family_ba"] = balanced_accuracy_score(fy, fp)
    r["family_recall"] = {f: float(((fp == i) & (fy == i)).sum() / max((fy == i).sum(), 1)) for i, f in enumerate(FAMS)}
    within = {}
    for f in FAMS:
        ids = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS[f]]
        m = np.isin(y, ids)
        if m.sum() and len(ids) > 1:
            sub = P[m][:, ids].argmax(1)
            within[f] = float((np.array(ids)[sub] == y[m]).mean())
    r["within_family_acc"] = within
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = sorted(((int(off[i, j]), ID_TO_LABEL[i], ID_TO_LABEL[j]) for i in range(n) for j in range(n) if off[i, j]), reverse=True)[:8]
    r["top_confusions"] = [{"n": a, "true": b, "pred": c} for a, b, c in pairs]
    if groups is not None:
        r["k2_ba"] = float(simulate_k2_balanced_accuracy([ID_TO_LABEL[i] for i in y], [ID_TO_LABEL[i] for i in pred], groups=groups))
        pb = []
        for g in np.unique(groups):
            m = groups == g
            pb.append((pred[m] == y[m]).mean())
        r["per_prompt_acc_mean"] = float(np.mean(pb))
        r["per_prompt_acc_std"] = float(np.std(pb))
    return r


def _last(tag):
    if not HISTORY.exists():
        return None, None
    rows = [json.loads(l) for l in HISTORY.read_text().splitlines() if l.strip()]
    rows = [x for x in rows if x["tag"] == tag]
    if not rows:
        return None, None
    return rows[-1], max(rows, key=lambda x: x["ba"])


def report(tag, y, P, groups=None, params=None, verbose=True, save=True):
    r = analyze(y, P, groups)
    prev, best = _last(tag)
    if verbose:
        d = ""
        if prev:
            d = f" | Δprev {100*(r['ba']-prev['ba']):+.2f} | Δbest {100*(r['ba']-best['ba']):+.2f}"
        print(f"\n--- [{tag}] BA={100*r['ba']:.2f}% acc={100*r['acc']:.2f}% family_BA={100*r['family_ba']:.2f}% top3={100*r['top3']:.1f}% logloss={r['logloss']:.3f}{d}")
        if "k2_ba" in r:
            print(f"    k2_BA={100*r['k2_ba']:.2f}% per-prompt acc {100*r['per_prompt_acc_mean']:.1f}±{100*r['per_prompt_acc_std']:.1f}%")
        print(f"    confidence mean={r['conf_mean']:.3f} on wrong={r['conf_wrong']:.3f}")
        print("    family recall: " + "  ".join(f"{k}={100*v:.0f}%" for k, v in r["family_recall"].items()))
        print("    within-family acc: " + "  ".join(f"{k}={100*v:.0f}%" for k, v in r["within_family_acc"].items()))
        worst = sorted(r["recall"].items(), key=lambda kv: kv[1])
        print("    worst: " + "  ".join(f"{k}={100*v:.0f}%" for k, v in worst[:5]) + " | best: " + "  ".join(f"{k}={100*v:.0f}%" for k, v in worst[-3:]))
        print("    top confusions: " + "; ".join(f"{c['true']}→{c['pred']}×{c['n']}" for c in r["top_confusions"][:5]))
    if save:
        HISTORY.parent.mkdir(parents=True, exist_ok=True)
        with HISTORY.open("a") as f:
            f.write(json.dumps({"tag": tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"), "params": params or {}, **r}) + "\n")
    return r


def component_table(y, lp_by_name, groups=None):
    rows = []
    for name, lp in lp_by_name.items():
        pred = lp.argmax(1)
        fy, fp = _family_vec(y), _family_probs(np.exp(lp - lp.max(1, keepdims=True))).argmax(1)
        rows.append((name, balanced_accuracy_score(y, pred), balanced_accuracy_score(fy, fp)))
    rows.sort(key=lambda r: -r[1])
    print("\n=== COMPONENT ABLATION (standalone) ===")
    print(f"{'component':28s} {'BA18':>7s} {'famBA':>7s}")
    for n, a, b in rows:
        print(f"{n:28s} {100*a:6.2f}% {100*b:6.2f}%")
    return rows


def log_mlflow(tag, params, r):
    try:
        from src.tracking import log_experiment_run

        metrics = {"val_balanced_accuracy": r["ba"], "family_ba": r["family_ba"], "logloss": r["logloss"], "top3": r["top3"]}
        if "k2_ba" in r:
            metrics["k2_balanced_accuracy"] = r["k2_ba"]
        for k, v in r["recall"].items():
            metrics[f"recall_{k}"] = v
        for k, v in r["within_family_acc"].items():
            metrics[f"within_{k}"] = v
        log_experiment_run(run_name=tag, params=params or {}, metrics=metrics, tags={"stage": "fold0"}, artifacts={"report.json": json.dumps(r, indent=2)})
    except Exception as e:
        print(f"mlflow logging skipped: {e}")
