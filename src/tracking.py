"""MLflow Experiment Tracking Integration with SQLite backend.

Ensures strict versioning of metrics, parameters, tags, and idea artifacts
without storing heavy model checkpoints to prevent disk exhaustion.
"""

import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional
import mlflow

DEFAULT_TRACKING_URI = "sqlite:///reports/mlflow.db"
DEFAULT_EXPERIMENT = "name-that-llm"


def get_git_commit() -> str:
    """Retrieve current short git commit hash."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def setup_mlflow(
    tracking_uri: str = DEFAULT_TRACKING_URI,
    experiment_name: str = DEFAULT_EXPERIMENT,
) -> None:
    """Configure MLflow SQLite backend and set active experiment."""
    # Ensure reports directory exists
    db_path = tracking_uri.replace("sqlite:///", "")
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_experiment_run(
    run_name: str,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    tags: Optional[Dict[str, str]] = None,
    idea_summary: Optional[str] = None,
    artifacts: Optional[Dict[str, str]] = None,
) -> str:
    """Log experiment execution with strict disk-safety guarantees.

    Args:
        run_name: Human-readable name for the experiment.
        params: Hyperparameters, model architecture configs.
        metrics: Validation and test metrics (e.g. val_ba, k2_ba).
        tags: Categorical tags (e.g. stage, model_family).
        idea_summary: Markdown string describing the hypothesis and why this idea was tried.
        artifacts: Dictionary of {filename: content_str} to log as text artifacts.

    Returns:
        MLflow run_id.
    """
    setup_mlflow()

    merged_tags = {
        "git_commit": get_git_commit(),
        "storage": "sqlite_lightweight",
    }
    if tags:
        merged_tags.update(tags)

    with mlflow.start_run(run_name=run_name) as run:
        # Log parameters
        mlflow.log_params(params)

        # Log metrics
        mlflow.log_metrics(metrics)

        # Log tags
        mlflow.set_tags(merged_tags)

        # Log idea description markdown artifact
        if idea_summary:
            mlflow.log_text(idea_summary, "idea_hypothesis.md")

        # Log any additional text/JSON artifacts
        if artifacts:
            for fname, content in artifacts.items():
                mlflow.log_text(content, fname)

        return run.info.run_id


def log_epoch_metrics(metrics: Dict[str, float], step: int) -> None:
    """Log metric dictionary for a specific epoch step in the currently active run."""
    try:
        mlflow.log_metrics(metrics, step=step)
    except Exception as e:
        print(f"Warning: Failed to log epoch metrics to MLflow: {e}")

