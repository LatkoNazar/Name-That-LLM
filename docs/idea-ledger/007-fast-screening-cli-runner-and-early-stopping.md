---
id: "007-fast-screening-cli-runner-and-early-stopping"
title: "Fast-Screening CLI Runner with Early Stopping and Sub-3-Minute Execution"
status: done
mode: afk
blocked_by: ["006-live-epoch-evaluator-and-mlflow-dashboard"]
spec: ".agents/specs/2026-11-18-fast-screening-deberta-pipeline.md"
---

# 007: Fast-Screening CLI Runner with Early Stopping and Sub-3-Minute Execution

## Vertical Slice Behavior (End-to-End)
A unified, ultra-fast CLI entrypoint (`scripts/screen_transformer.py`) that wires together the pre-tokenized 56k dataset, dynamic batch collator, native bfloat16 DeBERTa-v3, HierarchicalFamilyLoss, and live epoch evaluator. Trains for up to 6 epochs with early stopping (`patience=2`), completing a full single-fold screening experiment in under 3 minutes on RTX 3050.

## Layers Touched in This Slice
- **Runner Entrypoint:** `scripts/screen_transformer.py` CLI supporting `--model_name`, `--loss_type`, `--patience`, `--epochs`, `--batch_size`, and `--pool_samples_per_class`.
- **End-to-End Verification:** `./.agents/scripts/verify.sh --full` passes cleanly with all unit and integration tests green.

## Seam Tests & Acceptance Criteria
- [x] Early stopping aborts execution when validation BA fails to improve for 2 consecutive epochs.
- [x] Runner completes training and validation of 1 epoch of ~56k passages in under 60 seconds with dynamic padding and batch size 16.
- [x] Live terminal dashboard prints all metrics cleanly and logs run to `reports/mlflow.db`.
- [x] Full verification script passes.
