"""Production 5-fold prompt-disjoint OOF evaluation for clean MultimodalFoldPipeline + cls18 blend."""

import gc
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from src.diagnostics import log_mlflow, report
from src.features.distributions import extract_morphology_and_positional_anatomy
from src.features.pragmatic import extract_pragmatic_features
from src.labels import LABEL_TO_ID
from src.models.ensemble.multimodal_blend import (
    CONFUSION_GROUP_SPECS,
    DEFAULT_COMPONENT_WEIGHTS,
    MultimodalEnsembleBlend,
    fit_class_weights,
)
from src.models.openpool_sparse import OpenPoolSparseModel, load_clean_open_pool
from src.multimodal_pipeline import MultimodalFoldPipeline


def _load_multidepth(path: str) -> np.ndarray:
    z = np.load(path)
    layers = sorted(int(k.split("_")[1]) for k in z.files)
    return np.hstack([z[f"layer_{l}"].astype(np.float32) for l in layers])


def main() -> None:
    df = pd.read_csv("data/raw/train.csv")
    texts = df["text"].astype(str).values
    prompts = df["prompt_id"].values
    y_all = df["model"].map(LABEL_TO_ID).values
    n_rows = len(df)

    feats = np.load("artifacts/features/train_distributions.npz")
    X_dist = np.hstack(
        [
            feats["X_intr"],
            feats["X_markov"],
            feats["X_qwen"],
            feats["X_gpt2"],
            feats["X_cross"],
            extract_morphology_and_positional_anatomy(texts),
            extract_pragmatic_features(texts),
        ]
    )
    H4 = _load_multidepth("artifacts/features/qwen3_4b_multidepth.npz")
    H8 = _load_multidepth("artifacts/features/qwen3_8b_multidepth.npz")

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(df, y_all, groups=prompts))
    fold_ids = np.zeros(n_rows, dtype=np.int64)
    for fold, (_, val_idx) in enumerate(splits):
        fold_ids[val_idx] = fold

    op_cache = Path("artifacts/features/oof5_openpool_sparse.npz")
    if op_cache.is_file():
        opz = np.load(op_cache)
        op18_all = opz["op18"]
        op_specs_all = {name: opz[f"op_{name}"] for name, _ in CONFUSION_GROUP_SPECS}
    else:
        op_texts, op_y = load_clean_open_pool()
        op_model = OpenPoolSparseModel().fit_vocabulary(op_texts, op_y)
        X_tr_op = op_model.transform_texts(texts)
        op18_all = np.zeros((n_rows, 18), dtype=np.float32)
        op_specs_all = {name: np.zeros((n_rows, len(m)), dtype=np.float32) for name, m in CONFUSION_GROUP_SPECS}
        for tr_idx, val_idx in splits:
            op_model.fit_classifiers(X_tr_op[tr_idx], y_all[tr_idx])
            lp_g, sp_d = op_model.predict(X_tr_op[val_idx])
            op18_all[val_idx] = lp_g
            for name, arr in sp_d.items():
                op_specs_all[name][val_idx] = arr
        np.savez(op_cache, op18=op18_all, **{f"op_{k}": v for k, v in op_specs_all.items()})

    oof_comps = {k: np.zeros((n_rows, 18), dtype=np.float32) for k in DEFAULT_COMPONENT_WEIGHTS}
    oof_oqm = np.zeros((n_rows, 3), dtype=np.float32)
    oof_specs = {name: np.zeros((n_rows, len(m)), dtype=np.float32) for name, m in CONFUSION_GROUP_SPECS}
    oof_global = np.zeros((n_rows, 18), dtype=np.float64)
    global_blend = MultimodalEnsembleBlend(sinkhorn_weight=0.35, sinkhorn_temperature=1.0)

    for fold, (tr_idx, val_idx) in enumerate(splits):
        qz = np.load(f"artifacts/features/qlora_fold{fold}_preds.npz")
        dz = np.load(f"artifacts/features/deberta_large_fold{fold}_preds.npz")
        gz = np.load(f"artifacts/features/glm_edge_fold{fold}_preds.npz")

        tr_emb = {
            "h4": H4[tr_idx],
            "h8": H8[tr_idx],
            "qlora": qz["tr_feats"].astype(np.float32),
            "deberta": dz["tr_feats"].astype(np.float32),
            "glm_edge": gz["tr_feats"].astype(np.float32),
        }
        val_emb = {
            "h4": H4[val_idx],
            "h8": H8[val_idx],
            "qlora": qz["val_feats"].astype(np.float32),
            "deberta": dz["val_feats"].astype(np.float32),
            "glm_edge": gz["val_feats"].astype(np.float32),
        }

        pipe = MultimodalFoldPipeline(blend=global_blend, random_state=42)
        pipe.fit(texts[tr_idx], X_dist[tr_idx], tr_emb, y_all[tr_idx], prompts[tr_idx])
        comps, _, q_oqm, sp_probs = pipe.predict_components(
            texts[val_idx], X_dist[val_idx], val_emb, groups=None, qlora_probs=qz["P_val"]
        )
        comps["op18"] = op18_all[val_idx]
        for ce_tag in ("cross_modernbert", "cross_deberta"):
            ce_path = Path(f"artifacts/features/{ce_tag}_fold{fold}_preds.npz")
            if ce_path.is_file():
                comps[ce_tag] = np.load(ce_path)["lp_val"].astype(np.float32)

        for k, v in comps.items():
            if k in oof_comps:
                oof_comps[k][val_idx] = v
        oof_oqm[val_idx] = q_oqm
        for name, arr in sp_probs.items():
            oof_specs[name][val_idx] = arr

        oof_global[val_idx] = global_blend.predict_proba(
            comps,
            claude_vs_glm=None,
            openai_qwen_kimi=q_oqm,
            specialist_probs=sp_probs,
            openpool_specialist_probs={k: v[val_idx] for k, v in op_specs_all.items()},
        )
        fold_ba = balanced_accuracy_score(y_all[val_idx], oof_global[val_idx].argmax(1)) * 100
        print(f"Fold {fold} clean global cluster_sink BA = {fold_ba:.2f}%", flush=True)
        qz.close()
        dz.close()
        gz.close()
        del pipe, qz, dz, gz, tr_emb, val_emb, comps
        gc.collect()

    rep_global = report("prod_clean14/global_cluster_sink", y_all, oof_global, groups=prompts)
    log_mlflow("prod_clean14_global", global_blend.weights, rep_global)

    oof_cls18 = np.zeros((n_rows, 18), dtype=np.float64)
    for fold in range(5):
        tr_m = fold_ids != fold
        va_m = fold_ids == fold
        keys, w_mat = fit_class_weights({k: v[tr_m] for k, v in oof_comps.items()}, y_all[tr_m], reg_delta=0.12)
        c18_blend = MultimodalEnsembleBlend(
            class_weights=(keys, w_mat),
            judge_weight=0.20,
            specialist_weight=0.45,
            sinkhorn_weight=0.45,
            sinkhorn_temperature=1.8,
            openpool_spec_weight=0.35,
        )
        oof_cls18[va_m] = c18_blend.predict_proba(
            {k: v[va_m] for k, v in oof_comps.items()},
            claude_vs_glm=None,
            openai_qwen_kimi=oof_oqm[va_m],
            specialist_probs={k: v[va_m] for k, v in oof_specs.items()},
            openpool_specialist_probs={k: v[va_m] for k, v in op_specs_all.items()},
        )
        f_ba = balanced_accuracy_score(y_all[va_m], oof_cls18[va_m].argmax(1)) * 100
        print(f"Fold {fold} clean cls18_sink BA = {f_ba:.2f}%", flush=True)

    rep_cls18 = report("prod_clean14/cls18_sharpened_sink", y_all, oof_cls18, groups=prompts)
    log_mlflow("prod_clean14_cls18_sink", {"n_components": len(oof_comps), "reg_delta": 0.12, "sink_tau": 1.8, "sink_w": 0.45}, rep_cls18)


if __name__ == "__main__":
    main()
