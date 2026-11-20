"""Classify each response with Open Pool and frozen Qwen style projections."""

from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax

from src.features.distributions import extract_multidepth_hidden_states
from src.labels import ID_TO_LABEL, LABEL_TO_ID
from src.models.openpool_sparse import OpenPoolSparseModel, load_clean_open_pool
from src.models.two_way_gaussian import fit_two_way_gaussian, score_two_way_gaussian

QWEN_BACKBONES = {
    "4b": (
        "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c",
        (2, 4, 6, 8, 10, 12, 16, 20), 21,
    ),
    "8b": (
        "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218",
        (2, 4, 6, 8, 10, 12, 14, 16), 17,
    ),
}
CACHED_TRAIN_SHA256 = "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"


class IndependentTextClassifier:
    """Fit style projections using training prompts and score rows independently."""

    def __init__(self):
        self.open_pool = OpenPoolSparseModel()
        self.style_projections = {}

    def fit(self, texts, y, prompts, embeddings, open_pool_path):
        for tag in QWEN_BACKBONES:
            self.style_projections[tag] = fit_two_way_gaussian(
                embeddings[tag], y, prompts, n_classes=len(LABEL_TO_ID), d_max=128,
            )
        pool_texts, pool_y = load_clean_open_pool(open_pool_path)
        self.open_pool.fit_vocabulary(pool_texts, pool_y)
        self.open_pool.fit_global_classifier(self.open_pool.transform_texts(texts), y)
        self.open_pool.X_op_ = None
        self.open_pool.y_op_ = None
        return self

    def predict_proba(self, texts, embeddings):
        sparse = self.open_pool.predict_global(self.open_pool.transform_texts(texts))
        style = np.mean([
            score_two_way_gaussian(embeddings[tag], None, projection, T=2.5)
            for tag, projection in self.style_projections.items()
        ], axis=0)
        return softmax(0.5 * sparse + 0.5 * style, axis=1)


def _embeddings_for_backbone(texts, tag, cache, device, batch_size):
    model, revision, depths, truncate = QWEN_BACKBONES[tag]
    if cache is not None and cache.is_file():
        with np.load(cache) as features:
            matrix = np.hstack([features[f"layer_{layer}"].astype(np.float32) for layer in depths])
        if len(matrix) != len(texts):
            raise ValueError(f"{cache} has {len(matrix)} rows, expected {len(texts)}")
        return matrix

    features = extract_multidepth_hidden_states(
        texts, model_name=model, layers=depths, batch_size=batch_size,
        device=device, truncate_layers=truncate, quant4=True, revision=revision,
    )
    return np.hstack([features[f"layer_{layer}"].astype(np.float32) for layer in depths])


def predict_independent_submission(data_dir, artifacts_dir, test_df, open_pool_path, device, batch_size):
    """Fit the independent classifier and return the test IDs and predicted authors."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if test_df.empty:
        return pd.DataFrame({"id": test_df.id.astype(str), "model": pd.Series(dtype=str)})

    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    train_file = Path(data_dir) / "train.csv"
    with train_file.open("rb") as source:
        use_cache = file_digest(source, "sha256").hexdigest() == CACHED_TRAIN_SHA256
    train = pd.read_csv(train_file, dtype=str, keep_default_na=False)
    y = train.model.map(LABEL_TO_ID)
    if y.isna().any() or y.nunique() != len(LABEL_TO_ID):
        raise ValueError("Independent training requires examples from each of the 18 model labels")
    train_texts, test_texts = train.text.to_numpy(), test_df.text.to_numpy()

    training_embeddings, test_embeddings = {}, {}
    for tag in QWEN_BACKBONES:
        cache = Path(artifacts_dir) / "features" / f"qwen3_{tag}_multidepth.npz" if use_cache else None
        training_embeddings[tag] = _embeddings_for_backbone(train_texts, tag, cache, device, batch_size)
        test_embeddings[tag] = _embeddings_for_backbone(test_texts, tag, None, device, batch_size)

    estimator = IndependentTextClassifier().fit(
        train_texts, y.to_numpy(), train.prompt_id.to_numpy(), training_embeddings, open_pool_path,
    )
    labels = [ID_TO_LABEL[int(label)] for label in estimator.predict_proba(test_texts, test_embeddings).argmax(1)]
    return pd.DataFrame({"id": test_df.id.astype(str), "model": labels})
