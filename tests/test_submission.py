"""Seam tests for End-to-End Modular Inference and Submission Generation.

Verifies:
1. ModularInferencePipeline loads artifacts and tuned hyperparameters correctly.
2. End-to-end inference produces compliant submission DataFrame with columns ['id', 'model'].
3. String IDs with leading zeros are strictly preserved.
4. Row probabilities conserve provider mass and sum to 1.0.
5. scripts/make_submission.py CLI produces a compliant submission.parquet.
6. scripts/validate_submission.py validates compliance against test.csv.
7. notebooks/02_kaggle_submission.ipynb executes cleanly and outputs valid submission.
"""

from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest

from src.labels import LABELS, FAMILY_MEMBERS, LABEL_TO_ID
from src.data import load_train, load_test, find_data_dir
from src.inference import ModularInferencePipeline


@pytest.fixture
def test_data():
    """Load test data from data/raw or data/synthetic."""
    data_dir = find_data_dir()
    test_df = load_test(data_dir)
    return test_df.iloc[:20].copy()


def test_modular_inference_pipeline_predict_structure(test_data):
    """Test ModularInferencePipeline predictions format and constraints."""
    pipeline = ModularInferencePipeline.from_artifacts(
        artifacts_dir=Path("artifacts"),
        study_path=Path("reports/optuna_study.json"),
        data_dir=find_data_dir(),
    )

    preds_df = pipeline.predict(test_data)

    # 1. Structure
    assert isinstance(preds_df, pd.DataFrame)
    assert list(preds_df.columns) == ["id", "model"]
    assert len(preds_df) == len(test_data)

    # 2. String ID preservation
    assert (preds_df["id"].values == test_data["id"].values).all()
    assert all(isinstance(val, str) for val in preds_df["id"].values)

    # 3. Valid labels and no nulls
    assert not preds_df["model"].isnull().any()
    assert (preds_df["model"] != "").all()
    assert set(preds_df["model"]).issubset(set(LABELS))


def test_modular_inference_pipeline_predict_proba_conservation(test_data):
    """Test ModularInferencePipeline probability mass conservation."""
    pipeline = ModularInferencePipeline.from_artifacts(
        artifacts_dir=Path("artifacts"),
        study_path=Path("reports/optuna_study.json"),
        data_dir=find_data_dir(),
    )

    probs = pipeline.predict_proba(test_data)

    # 1. Shape and range
    assert probs.shape == (len(test_data), len(LABELS))
    assert not np.isnan(probs).any()
    assert not np.isinf(probs).any()
    assert (probs >= 0.0).all()
    assert (probs <= 1.0).all()

    # 2. Sum to 1.0 per row
    row_sums = probs.sum(axis=1)
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-5)


def test_make_submission_and_validation_cli(tmp_path):
    """Test make_submission.py CLI followed by validate_submission.py CLI."""
    out_parquet = tmp_path / "submission.parquet"
    data_dir = find_data_dir()
    test_csv = data_dir / "test.csv"

    # Run make_submission.py
    cmd_make = [
        sys.executable,
        "scripts/make_submission.py",
        "--data_dir",
        str(data_dir),
        "--output_path",
        str(out_parquet),
    ]
    res_make = subprocess.run(cmd_make, capture_output=True, text=True)
    assert res_make.returncode == 0, f"make_submission failed:\nSTDOUT: {res_make.stdout}\nSTDERR: {res_make.stderr}"
    assert out_parquet.is_file()

    # Run validate_submission.py
    cmd_val = [
        sys.executable,
        "scripts/validate_submission.py",
        "--submission",
        str(out_parquet),
        "--test_path",
        str(test_csv),
    ]
    res_val = subprocess.run(cmd_val, capture_output=True, text=True)
    assert res_val.returncode == 0, f"validate_submission failed:\nSTDOUT: {res_val.stdout}\nSTDERR: {res_val.stderr}"
    assert "ALL CHECKS PASSED" in res_val.stdout


def test_kaggle_notebook_cells_execution(tmp_path):
    """Test that notebooks/02_kaggle_submission.ipynb executes cleanly and generates valid submission."""
    nb_path = Path("notebooks/02_kaggle_submission.ipynb")
    assert nb_path.is_file(), "02_kaggle_submission.ipynb notebook does not exist"

    with open(nb_path, "r", encoding="utf-8") as f:
        nb_json = json.load(f)

    # Execute all code cells in an isolated namespace
    ns = {"__name__": "__main__"}
    for cell_idx, cell in enumerate(nb_json.get("cells", [])):
        if cell.get("cell_type") == "code":
            code = "".join(cell.get("source", []))
            try:
                exec(code, ns)
            except Exception as e:
                pytest.fail(f"Cell {cell_idx} raised an exception: {e}\nCode:\n{code[:300]}")

    # Verify submission.parquet was produced
    sub_parquet = Path("submission.parquet")
    assert sub_parquet.is_file()
    sub_df = pd.read_parquet(sub_parquet)
    assert list(sub_df.columns) == ["id", "model"]
    assert not sub_df["model"].isnull().any()
    assert set(sub_df["model"]).issubset(set(LABELS))
