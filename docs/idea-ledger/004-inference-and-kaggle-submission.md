---
id: "004-inference-and-kaggle-submission"
title: "End-to-End Modular Inference & Kaggle Notebook"
status: done
mode: afk
blocked_by: []
spec: ".agents/specs/2026-11-17-modular-ensemble-specialists.md"
---

# 004: End-to-End Modular Inference & Kaggle Notebook

## Vertical Slice Behavior (End-to-End)
Loads saved model and specialist artifacts from `artifacts/models/`, applies the tuned Optuna weights and LogSumExp combiner, runs single-path direct inference on any test set, and generates a valid `submission.parquet`. Updates `notebooks/02_kaggle_submission.ipynb` to be 100% self-contained and reproducible.

## Layers Touched in This Slice
- **Inference CLI:** `scripts/make_submission.py` updated to load modular artifacts.
- **Verification CLI:** `scripts/validate_submission.py` ensuring parquet compliance.
- **Kaggle Notebook:** `notebooks/02_kaggle_submission.ipynb` updated with clean, concise, self-contained modular inference.
- **Full Verification:** `./.agents/scripts/verify.sh --full`.

## Seam Tests & Acceptance Criteria
- [ ] `submission.parquet` matches `test.csv` row count and IDs exactly.
- [ ] No nulls, valid labels in all predictions.
- [ ] Notebook runs offline in < 2 minutes on CPU and executes cleanly on test fixture.
- [ ] Full verification loop `./.agents/scripts/verify.sh --full` passes 100%.
