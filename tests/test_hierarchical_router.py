"""Unit and integration tests for Native Tokenizer Hierarchical Router."""

import pytest
import numpy as np
import pandas as pd

from src.labels import LABELS, FAMILY_MEMBERS, LABEL_TO_ID
from src.features.native_tokenizers import NativeTokenizerExtractor
from src.models.hierarchical_router import HierarchicalTokenizerRouter


@pytest.fixture
def sample_dataset():
    # Construct a minimal balanced dataset with 2 samples per model
    texts = []
    models = []
    prompts = []
    for p_id in range(10):
        for m in LABELS:
            texts.append(f"This is an insightful passage describing advanced science written by {m}.")
            models.append(m)
            prompts.append(f"prompt_{p_id}")
    return pd.DataFrame({"id": [f"id_{i}" for i in range(len(texts))], "text": texts, "model": models, "prompt_id": prompts})


def test_native_tokenizer_extractor(sample_dataset):
    extractor = NativeTokenizerExtractor(max_features=200)
    X = extractor.fit_transform(sample_dataset["text"].iloc[:20].values)
    assert X.shape[0] == 20
    assert X.shape[1] > 0
    # Transform unseen
    X_val = extractor.transform(["Another passage testing tokenization."])
    assert X_val.shape[0] == 1
    assert X_val.shape[1] == X.shape[1]


def test_hierarchical_router_fit_and_predict(sample_dataset):
    router = HierarchicalTokenizerRouter(max_features=100)
    router.fit(sample_dataset)

    test_texts = [
        "Photosynthesis allows plants to convert solar radiation into glucose.",
        "Deep learning architectures process hierarchical representations.",
    ]
    probs = router.predict_proba(test_texts)

    assert probs.shape == (2, len(LABELS))
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    preds = router.predict(test_texts)
    assert len(preds) == 2
    assert all(p in LABELS for p in preds)
