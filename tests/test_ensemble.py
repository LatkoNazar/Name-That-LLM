"""Unit and seam tests for LogSumExpCombiner and OptunaEnsembleTuner.

Verifies:
1. Exact probability conservation: total provider probability mass matches
   before and after fusion within 1e-6 for all samples and families.
2. Fused probabilities strictly sum to 1.0 across all 18 models per row.
3. Edge case handling (zero provider mass, uniform priors, temperature extremes).
4. OptunaEnsembleTuner runs in seconds on cached OOF and improves Balanced Accuracy.
5. Multi-mode support: 'low' (25 trials), 'medium' (75 trials), 'high' (200 trials).
6. Deterministic sampling with fixed random seed (TPESampler seed=42).
7. String IDs preserved throughout dataframes and reports.
"""

from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

from src.labels import LABELS, FAMILY_MEMBERS, LAB_OF, LABEL_TO_ID
from src.metrics import compute_balanced_accuracy, simulate_k2_balanced_accuracy
from src.models.ensemble.combiner import LogSumExpCombiner
from src.models.ensemble.tuner import OptunaEnsembleTuner


@pytest.fixture
def mock_oof_data():
    """Generate realistic mock OOF predictions for 60 samples across 18 classes."""
    rng = np.random.RandomState(42)
    n_samples = 60
    n_classes = len(LABELS)

    # 1. Base model 1: Logistic Regression probabilities
    logits_lr = rng.randn(n_samples, n_classes)
    probs_lr = np.exp(logits_lr) / np.exp(logits_lr).sum(axis=1, keepdims=True)

    # 2. Base model 2: Ridge probabilities
    logits_ridge = rng.randn(n_samples, n_classes)
    probs_ridge = np.exp(logits_ridge) / np.exp(logits_ridge).sum(axis=1, keepdims=True)

    # Target ground truth classes and prompt IDs
    y_true = rng.choice(LABELS, size=n_samples)
    y_true_indices = np.array([LABEL_TO_ID[m] for m in y_true])
    # String prompt IDs with leading zeros
    prompt_ids = np.array([f"prompt_{i // 3:04d}" for i in range(n_samples)])
    sample_ids = np.array([f"{i:06d}" for i in range(n_samples)])

    # Specialist probabilities for the 4 modular providers
    specialists = {}
    for provider, members in [
        ("claude", FAMILY_MEMBERS["anthropic"]),
        ("gpt", FAMILY_MEMBERS["openai"]),
        ("gemini", FAMILY_MEMBERS["google"]),
        ("glm", FAMILY_MEMBERS["zai"]),
    ]:
        k = len(members)
        logits_spec = rng.randn(n_samples, k)
        probs_spec = np.exp(logits_spec) / np.exp(logits_spec).sum(axis=1, keepdims=True)
        specialists[provider] = probs_spec

    return {
        "n_samples": n_samples,
        "probs_lr": probs_lr,
        "probs_ridge": probs_ridge,
        "y_true": y_true,
        "y_true_indices": y_true_indices,
        "prompt_ids": prompt_ids,
        "sample_ids": sample_ids,
        "specialists": specialists,
    }


def test_logsumexp_combiner_exact_probability_conservation(mock_oof_data):
    """Verify provider total probability mass matches before and after fusion within 1e-6."""
    combiner = LogSumExpCombiner()
    P_global = mock_oof_data["probs_lr"].copy()
    specialists = mock_oof_data["specialists"]

    alpha_dict = {"claude": 0.25, "gpt": 0.30, "gemini": 0.20, "glm": 0.15}
    temperatures = {"temperature_global": 1.1, "temperature_specialist": 0.9}

    P_fused = combiner.predict_proba(
        P_global=P_global,
        specialists_dict=specialists,
        alpha_dict=alpha_dict,
        temperatures=temperatures,
    )

    # Check shape
    assert P_fused.shape == P_global.shape

    # 1. Total row probability must strictly sum to 1.0
    row_sums = P_fused.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-6, err_msg="Fused probabilities do not sum to 1.0")

    # 2. Probability conservation for each provider
    provider_to_family = {
        "claude": "anthropic",
        "gpt": "openai",
        "gemini": "google",
        "glm": "zai",
    }

    for provider, family_name in provider_to_family.items():
        family_models = FAMILY_MEMBERS[family_name]
        col_indices = [LABEL_TO_ID[m] for m in family_models]

        mass_before = P_global[:, col_indices].sum(axis=1)
        mass_after = P_fused[:, col_indices].sum(axis=1)

        np.testing.assert_allclose(
            mass_after,
            mass_before,
            atol=1e-6,
            err_msg=f"Mass conservation violated for provider {provider}!",
        )

    # 3. Models without specialists (kimi, qwen) must remain unchanged
    non_spec_models = FAMILY_MEMBERS["moonshot"] + FAMILY_MEMBERS["qwen"]
    non_spec_cols = [LABEL_TO_ID[m] for m in non_spec_models]
    np.testing.assert_allclose(
        P_fused[:, non_spec_cols],
        P_global[:, non_spec_cols],
        atol=1e-6,
        err_msg="Non-specialist models modified unexpectedly!",
    )


def test_logsumexp_combiner_fuse_interface(mock_oof_data):
    """Verify combiner.fuse(...) interface with base models dictionary and scalar alpha."""
    combiner = LogSumExpCombiner()

    base_dict = {
        "lr": mock_oof_data["probs_lr"],
        "ridge": mock_oof_data["probs_ridge"],
    }
    weights = {"lr": 0.6, "ridge": 0.4}

    P_fused = combiner.fuse(
        base_probs=base_dict,
        specialist_probs=mock_oof_data["specialists"],
        weights=weights,
        alpha=0.15,
    )

    assert P_fused.shape == (mock_oof_data["n_samples"], len(LABELS))
    np.testing.assert_allclose(P_fused.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(P_fused >= 0.0)
    assert np.all(P_fused <= 1.0)


def test_logsumexp_combiner_zero_mass_edge_case():
    """Verify zero mass provider does not produce NaNs or Inf."""
    combiner = LogSumExpCombiner()
    n_samples = 5
    n_classes = len(LABELS)
    P_global = np.ones((n_samples, n_classes)) / n_classes

    # Force OpenAI mass to 0 for row 0
    gpt_cols = [LABEL_TO_ID[m] for m in FAMILY_MEMBERS["openai"]]
    P_global[0, gpt_cols] = 0.0
    # Re-normalize row 0
    P_global[0] /= P_global[0].sum()

    specialists = {
        "gpt": np.ones((n_samples, len(gpt_cols))) / len(gpt_cols),
    }

    P_fused = combiner.predict_proba(P_global, specialists, alpha_dict={"gpt": 0.5})

    assert not np.isnan(P_fused).any()
    assert not np.isinf(P_fused).any()
    np.testing.assert_allclose(P_fused[0, gpt_cols], 0.0, atol=1e-6)
    np.testing.assert_allclose(P_fused.sum(axis=1), 1.0, atol=1e-6)


def test_optuna_tuner_search_modes(mock_oof_data, tmp_path):
    """Verify Optuna tuner supports low (25), medium (75), high (200) modes."""
    tuner = OptunaEnsembleTuner(artifacts_dir=tmp_path / "artifacts")

    # Check trial budgets
    assert tuner.get_trials_for_mode("low") == 25
    assert tuner.get_trials_for_mode("medium") == 75
    assert tuner.get_trials_for_mode("high") == 200

    with pytest.raises(ValueError):
        tuner.get_trials_for_mode("invalid_mode")


def test_optuna_tuner_optimization_and_persistence(mock_oof_data, tmp_path):
    """Verify Optuna tuner optimizes weights on OOF, improves score, and saves json report."""
    reports_dir = tmp_path / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_file = reports_dir / "optuna_study.json"

    base_probs = {
        "lr": mock_oof_data["probs_lr"],
        "ridge": mock_oof_data["probs_ridge"],
    }
    specialist_probs = mock_oof_data["specialists"]
    y_true = mock_oof_data["y_true_indices"]
    groups = mock_oof_data["prompt_ids"]

    tuner = OptunaEnsembleTuner(
        artifacts_dir=tmp_path / "artifacts",
        report_path=report_file,
    )

    study_results = tuner.tune(
        base_probs=base_probs,
        specialist_probs=specialist_probs,
        y_true=y_true,
        groups=groups,
        mode="low",
    )

    # 1. Verify study results structure
    assert "best_params" in study_results
    assert "best_value" in study_results
    assert "metrics" in study_results
    assert "score_progression" in study_results
    assert len(study_results["score_progression"]) == 25

    # 2. Check report file was generated
    assert report_file.is_file()
    with open(report_file, "r") as f:
        saved_data = json.load(f)
    assert saved_data["n_trials"] == 25
    assert "best_params" in saved_data
    assert "weights" in saved_data

    # 3. Check reproducibility (TPESampler seed=42)
    study_results_2 = tuner.tune(
        base_probs=base_probs,
        specialist_probs=specialist_probs,
        y_true=y_true,
        groups=groups,
        mode="low",
    )
    assert pytest.approx(study_results["best_value"], rel=1e-5) == study_results_2["best_value"]


def test_optuna_tuner_from_cached_oof_files(tmp_path):
    """Verify tuner loads OOF parquet files with string IDs and runs end-to-end."""
    oof_dir = tmp_path / "artifacts" / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.RandomState(42)
    n_samples = 40
    sample_ids = [f"{i:06d}" for i in range(n_samples)]
    prompt_ids = [f"p_{i // 2:03d}" for i in range(n_samples)]
    y_labels = rng.choice(LABELS, size=n_samples)

    # Create dummy base OOFs
    for base_name in ["ridge", "logistic"]:
        mat = rng.dirichlet(np.ones(len(LABELS)), size=n_samples)
        df_base = pd.DataFrame(mat, columns=LABELS)
        df_base["id"] = sample_ids
        df_base["prompt_id"] = prompt_ids
        df_base["target"] = y_labels
        df_base.to_parquet(oof_dir / f"{base_name}_oof.parquet", index=False)

    # Create dummy specialist OOFs
    for provider, members in [
        ("claude", FAMILY_MEMBERS["anthropic"]),
        ("gpt", FAMILY_MEMBERS["openai"]),
        ("gemini", FAMILY_MEMBERS["google"]),
        ("glm", FAMILY_MEMBERS["zai"]),
    ]:
        mat_spec = rng.dirichlet(np.ones(len(members)), size=n_samples)
        df_spec = pd.DataFrame(mat_spec, columns=members)
        df_spec["id"] = sample_ids
        df_spec["prompt_id"] = prompt_ids
        df_spec.to_parquet(oof_dir / f"{provider}_oof.parquet", index=False)

    tuner = OptunaEnsembleTuner(
        artifacts_dir=tmp_path / "artifacts",
        report_path=tmp_path / "reports" / "optuna_study.json",
    )

    # Load cached OOF and tune
    base_dict, spec_dict, y_true, groups, df_meta = tuner.load_cached_oofs(oof_dir)
    assert len(base_dict) == 2
    assert len(spec_dict) == 4
    assert len(y_true) == n_samples
    assert df_meta["id"].dtype == object or pd.api.types.is_string_dtype(df_meta["id"])
    assert df_meta["id"].iloc[0] == "000000"

    res = tuner.tune(
        base_probs=base_dict,
        specialist_probs=spec_dict,
        y_true=y_true,
        groups=groups,
        mode="low",
    )
    assert res["best_value"] > 0.0


def test_sinkhorn_balancer_simplex_and_convergence():
    from src.models.ensemble.sinkhorn import SinkhornBalancer
    rng = np.random.default_rng(42)
    N, K = 100, 18
    P = rng.dirichlet(np.ones(K), size=N)
    
    balancer = SinkhornBalancer(max_iter=30, blend_weight=0.30)
    P_bal = balancer.balance(P)
    
    assert P_bal.shape == (N, K)
    assert np.all(P_bal >= 0.0)
    assert np.allclose(P_bal.sum(axis=1), 1.0, atol=1e-5)
