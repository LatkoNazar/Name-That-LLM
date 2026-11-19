"""Production 5-fold prompt-disjoint OOF evaluation for MultimodalFoldPipeline + MultimodalEnsembleBlend."""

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
from src.models.ensemble.multimodal_blend import CONFUSION_GROUP_SPECS, MultimodalEnsembleBlend
from src.models.native_bpe_openpool import NativeBPEOpenPoolModel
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

    oof_probs = np.zeros((len(df), 18), dtype=np.float64)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(df, y_all, groups=prompts))
    blend = MultimodalEnsembleBlend()

    op_cache = Path("artifacts/features/oof5_openpool_sparse.npz")
    if op_cache.is_file():
        opz = np.load(op_cache)
        op18_all = opz["op18"]
        op_specs_all = {name: opz[f"op_{name}"] for name, _ in CONFUSION_GROUP_SPECS}
    else:
        op_texts, op_y = load_clean_open_pool()
        op_model = OpenPoolSparseModel().fit_vocabulary(op_texts, op_y)
        X_tr_op = op_model.transform_texts(texts)
        op18_all = np.zeros((len(df), 18), dtype=np.float32)
        op_specs_all = {name: np.zeros((len(df), len(m)), dtype=np.float32) for name, m in CONFUSION_GROUP_SPECS}
        for tr_idx, val_idx in splits:
            op_model.fit_classifiers(X_tr_op[tr_idx], y_all[tr_idx])
            lp_g, sp_d = op_model.predict(X_tr_op[val_idx])
            op18_all[val_idx] = lp_g
            for name, arr in sp_d.items():
                op_specs_all[name][val_idx] = arr
        np.savez(op_cache, op18=op18_all, **{f"op_{k}": v for k, v in op_specs_all.items()})

    bpe_cache = Path("artifacts/features/oof5_6native_bpe.npz")
    if bpe_cache.is_file():
        bpez = np.load(bpe_cache)
        bpe6_svc = bpez["bpe6_svc"]
        bpe6_nb_cal = bpez["bpe6_nb_cal"]
        bpe_specs_all = {name: bpez[f"bpe_{name}"] for name, _ in CONFUSION_GROUP_SPECS}
    else:
        op_texts, op_y = load_clean_open_pool()
        bpe6_svc, bpe6_nb_cal, bpe_specs_all = NativeBPEOpenPoolModel().fit_predict_oof(
            op_texts, op_y, texts, y_all, splits
        )
        np.savez(
            bpe_cache,
            bpe6_svc=bpe6_svc,
            bpe6_nb_cal=bpe6_nb_cal,
            **{f"bpe_{k}": v for k, v in bpe_specs_all.items()},
        )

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

        extra_lp = {
            "op18": op18_all[val_idx],
            "bpe6_svc": bpe6_svc[val_idx],
            "bpe6_nb_cal": bpe6_nb_cal[val_idx],
        }
        for ce_tag in ("cross_modernbert", "cross_deberta"):
            ce_path = Path(f"artifacts/features/{ce_tag}_fold{fold}_preds.npz")
            if ce_path.is_file():
                extra_lp[ce_tag] = np.load(ce_path)["lp_val"].astype(np.float32)

        pipe = MultimodalFoldPipeline(blend=blend, random_state=42)
        pipe.fit(texts[tr_idx], X_dist[tr_idx], tr_emb, y_all[tr_idx], prompts[tr_idx])
        oof_probs[val_idx] = pipe.predict_proba(
            texts[val_idx],
            X_dist[val_idx],
            val_emb,
            groups=None,
            qlora_probs=qz["P_val"],
            extra_log_probs=extra_lp,
            openpool_specialist_probs={k: v[val_idx] for k, v in op_specs_all.items()},
            bpe_specialist_probs={k: v[val_idx] for k, v in bpe_specs_all.items()},
        )
        fold_ba = balanced_accuracy_score(y_all[val_idx], oof_probs[val_idx].argmax(1)) * 100
        print(f"Fold {fold} cluster_sink BA = {fold_ba:.2f}%", flush=True)
        qz.close()
        dz.close()
        gz.close()
        del pipe, qz, dz, gz, tr_emb, val_emb, extra_lp
        gc.collect()

    rep = report("prod_multimodal_oof/cluster_sink", y_all, oof_probs, groups=prompts)
    log_mlflow("prod_multimodal_oof_cluster", blend.weights, rep)


if __name__ == "__main__":
    main()
