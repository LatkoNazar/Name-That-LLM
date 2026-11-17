"""Seam tests for Modular Provider Specialists and OOF Caching.

Verifies:
1. BaseSpecialist contract conformance and target_models probability distributions.
2. Independent fit, predict_proba, save, and load for Claude, GPT, Gemini, and GLM specialists.
3. Serialization / deserialization identical prediction preservation.
4. OOF probability caching to parquet with string sample IDs and exact shapes.
5. Local within-family Balanced Accuracy improvement over naive global baseline.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.labels import LABELS, FAMILY_MEMBERS
from src.data import load_train
from src.models.base import BaseSpecialist
from src.models.specialists import (
    ClaudeSpecialist,
    GPTSpecialist,
    GeminiSpecialist,
    GLMSpecialist,
)
from src.metrics import compute_balanced_accuracy


SPECIALIST_CLASSES = [
    (ClaudeSpecialist, "claude", FAMILY_MEMBERS["anthropic"]),
    (GPTSpecialist, "gpt", FAMILY_MEMBERS["openai"]),
    (GeminiSpecialist, "gemini", FAMILY_MEMBERS["google"]),
    (GLMSpecialist, "glm", FAMILY_MEMBERS["zai"]),
]


@pytest.fixture
def synthetic_train_df():
    data_path = Path("data/synthetic")
    return load_train(data_path)


def test_specialist_attributes_and_contract():
    """Verify each specialist satisfies BaseSpecialist interface and attributes."""
    for cls, expected_provider, expected_models in SPECIALIST_CLASSES:
        specialist = cls()
        assert isinstance(specialist, BaseSpecialist)
        assert specialist.provider_name == expected_provider
        assert specialist.target_models == expected_models
        assert len(specialist.target_models) == len(expected_models)


@pytest.mark.parametrize("cls,provider,target_models", SPECIALIST_CLASSES)
def test_specialist_fit_and_predict_numeric(cls, provider, target_models):
    """Verify specialist fits on numeric features and outputs valid probabilities."""
    rng = np.random.RandomState(42)
    n_samples = 30
    n_features = 129
    n_classes = len(target_models)

    X = rng.randn(n_samples, n_features).astype(np.float32)
    y = rng.choice(target_models, size=n_samples)

    specialist = cls()
    specialist.fit(X, y)

    probs = specialist.predict_proba(X)
    assert probs.shape == (n_samples, n_classes)
    assert np.all(probs >= 0.0)
    assert np.all(probs <= 1.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    preds = specialist.predict(X)
    assert len(preds) == n_samples
    assert all(p in target_models for p in preds)


@pytest.mark.parametrize("cls,provider,target_models", SPECIALIST_CLASSES)
def test_specialist_save_load_preserves_predictions(cls, provider, target_models, tmp_path):
    """Verify save and load produce bitwise identical predictions."""
    rng = np.random.RandomState(42)
    n_samples = 25
    n_features = 129

    X = rng.randn(n_samples, n_features).astype(np.float32)
    y = rng.choice(target_models, size=n_samples)

    specialist = cls()
    specialist.fit(X, y)
    probs_orig = specialist.predict_proba(X)

    save_dir = tmp_path / provider
    specialist.save(save_dir)

    assert (save_dir / "meta.json").is_file()
    assert (save_dir / "model.joblib").is_file()

    loaded = cls.load(save_dir)
    assert loaded.provider_name == provider
    assert loaded.target_models == target_models

    probs_loaded = loaded.predict_proba(X)
    np.testing.assert_allclose(probs_orig, probs_loaded, atol=1e-6)


def test_specialist_fit_and_predict_text(synthetic_train_df):
    """Verify specialist can fit directly on text inputs and prompt_ids."""
    for cls, provider, target_models in SPECIALIST_CLASSES:
        df_sub = synthetic_train_df[synthetic_train_df["model"].isin(target_models)].copy()
        specialist = cls()
        specialist.fit(
            X=df_sub["text"].values,
            y=df_sub["model"].values,
            prompt_ids=df_sub["prompt_id"].values,
        )

        probs = specialist.predict_proba(df_sub["text"].values)
        assert probs.shape == (len(df_sub), len(target_models))
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)


def test_specialist_within_family_improvement(synthetic_train_df):
    """Verify specialist local BA exceeds naive baseline by at least +2% on synthetic data."""
    for cls, provider, target_models in SPECIALIST_CLASSES:
        df_sub = synthetic_train_df[synthetic_train_df["model"].isin(target_models)].copy()
        y_true = df_sub["model"].values
        chance_ba = 1.0 / len(target_models)

        specialist = cls()
        specialist.fit(
            X=df_sub["text"].values,
            y=df_sub["model"].values,
            prompt_ids=df_sub["prompt_id"].values,
        )

        probs = specialist.predict_proba(df_sub["text"].values)
        preds = specialist.predict(df_sub["text"].values)
        local_ba = compute_balanced_accuracy(y_true, preds)

        # Improvement over chance should be substantial (>= +2% over chance)
        assert local_ba >= chance_ba + 0.02, (
            f"{provider} local BA {local_ba:.4f} did not beat chance {chance_ba:.4f} by +2%"
        )


def test_train_specialists_oof_caching(tmp_path, synthetic_train_df):
    """Verify OOF caching generates parquet files with string IDs and shape (N, K)."""
    from scripts.train_specialists import run_specialist_cv

    artifacts_dir = tmp_path / "artifacts"
    oof_dir = artifacts_dir / "oof"
    models_dir = artifacts_dir / "models"

    metrics = run_specialist_cv(
        train_df=synthetic_train_df,
        artifacts_dir=artifacts_dir,
        n_splits=3,  # fast 3 splits for testing
    )

    assert len(metrics) == 4
    for _, provider, target_models in SPECIALIST_CLASSES:
        assert provider in metrics
        assert metrics[provider]["balanced_accuracy"] > 1.0 / len(target_models)

        # Check OOF parquet file
        oof_path = oof_dir / f"{provider}_oof.parquet"
        assert oof_path.is_file(), f"Missing OOF file {oof_path}"

        df_oof = pd.read_parquet(oof_path)
        assert len(df_oof) == len(synthetic_train_df)
        assert "id" in df_oof.columns
        assert df_oof["id"].dtype == object or pd.api.types.is_string_dtype(df_oof["id"])

        # Check leading zeros are preserved (e.g. '000001')
        first_id = str(df_oof["id"].iloc[0])
        assert first_id == str(synthetic_train_df["id"].iloc[0])

        for model in target_models:
            assert model in df_oof.columns

        prob_mat = df_oof[target_models].values
        assert prob_mat.shape == (len(synthetic_train_df), len(target_models))
        np.testing.assert_allclose(prob_mat.sum(axis=1), 1.0, atol=1e-4)

        # Check model artifact saved
        model_save_dir = models_dir / provider
        assert (model_save_dir / "meta.json").is_file()
        assert (model_save_dir / "model.joblib").is_file()
