"""Production 5-fold prompt-disjoint OOF evaluation for MultimodalFoldPipeline + MultimodalEnsembleBlend."""

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from src.diagnostics import log_mlflow, report
from src.features.distributions import extract_morphology_and_positional_anatomy
from src.features.pragmatic import extract_pragmatic_features
from src.labels import LABEL_TO_ID
from src.models.ensemble.multimodal_blend import MultimodalEnsembleBlend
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
    blend = MultimodalEnsembleBlend()

    for fold, (tr_idx, val_idx) in enumerate(sgkf.split(df, y_all, groups=prompts)):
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

        pipe = MultimodalFoldPipeline(blend=blend, random_state=42)
        pipe.fit(texts[tr_idx], X_dist[tr_idx], tr_emb, y_all[tr_idx], prompts[tr_idx])
        oof_probs[val_idx] = pipe.predict_proba(
            texts[val_idx],
            X_dist[val_idx],
            val_emb,
            groups=None,
            qlora_probs=qz["P_val"],
        )
        fold_ba = balanced_accuracy_score(y_all[val_idx], oof_probs[val_idx].argmax(1)) * 100
        print(f"Fold {fold} cluster_sink BA = {fold_ba:.2f}%")

    rep = report("prod_multimodal_oof/cluster_sink", y_all, oof_probs, groups=prompts)
    log_mlflow("prod_multimodal_oof_cluster", blend.weights, rep)


if __name__ == "__main__":
    main()
