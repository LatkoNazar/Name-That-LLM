---
id: "003-logsumexp-combiner-and-optuna-tuner"
title: "LogSumExp Combiner & Multi-Mode Optuna Tuner"
status: done
mode: afk
blocked_by: []
spec: ".agents/specs/2026-11-17-modular-ensemble-specialists.md"
---

# 003: LogSumExp Combiner & Multi-Mode Optuna Tuner

## Vertical Slice Behavior (End-to-End)
Takes the cached OOF predictions from base models and all 4 provider specialists, executes LogSumExp Invariant Fusion (preserving total provider probability mass), and runs Optuna Bayesian Optimization across 3 search modes (`low`: 25, `medium`: 75, `high`: 200 trials) to find the optimal ensemble weights and specialist residual $\alpha$ maximizing realistic $k \approx 2$ Balanced Accuracy.

## Layers Touched in This Slice
- **Ensemble Engine:**
  - `src/models/ensemble/combiner.py`: `LogSumExpCombiner.fuse(base_probs, specialist_probs, weights, alpha)`
  - `src/models/ensemble/tuner.py`: `OptunaEnsembleTuner.tune(...)`
- **CLI / Script:** `scripts/tune_ensemble.py --mode [low|medium|high]`
- **Report Output:** `reports/optuna_study.json` storing best hyperparameters, score progression, and weight matrices.

## Seam Tests & Acceptance Criteria
- [x] LogSumExp invariant is mathematically verified: for every sample, sum of probabilities for each provider before and after specialist fusion is identical within `1e-6`.
- [x] Optuna tuner runs on cached OOF in <30s on `low` mode and yields higher Balanced Accuracy than any individual base model.
- [x] `./.agents/scripts/verify.sh --affected` passes with zero errors.
