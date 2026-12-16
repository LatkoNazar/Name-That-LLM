---
id: "006-live-epoch-evaluator-and-mlflow-dashboard"
title: "Live Multi-Metric Epoch Evaluator and SQLite MLflow Dashboard"
status: done
mode: afk
blocked_by: ["005-fast-screening-data-and-dynamic-collator"]
spec: ".agents/specs/2026-11-18-fast-screening-deberta-pipeline.md"
---

# 006: Live Multi-Metric Epoch Evaluator and SQLite MLflow Dashboard

## Vertical Slice Behavior (End-to-End)
Evaluates model validation predictions on every epoch and produces a comprehensive competition metrics report: official Kaggle Macro Balanced Accuracy, simulated Public Leaderboard ($k \approx 2$) Balanced Accuracy (with $r = 0.91$ correlation), and within-family accuracies for Claude, GPT, Gemini, and GLM. Logs these metrics per epoch step directly to `sqlite:///reports/mlflow.db` to visualize training curves live.

## Layers Touched in This Slice
- **Deep Module Facade:** `src/models/transformer/evaluator.py` exposing `LiveEpochEvaluator`.
- **Tracking Bridge:** `src/tracking.py` enhanced with `log_epoch_metrics(run_id, step, metrics)` for step-level tracking without heavy artifacts.
- **Unit & Seam Tests:** `tests/test_live_evaluator.py` verifying metric calculation math, family index slicing, and MLflow step writes.

## Seam Tests & Acceptance Criteria
- [x] `LiveEpochEvaluator` computes exact Macro BA matching `sklearn.metrics.balanced_accuracy_score`.
- [x] Simulated $k \approx 2$ BA subsampling runs across groups and produces bounded, deterministic scores.
- [x] Within-family accuracies correctly isolate model subsets for Anthropic, OpenAI, Google, and ZHIPU.
- [x] MLflow logs step-level metrics into SQLite database without error.
