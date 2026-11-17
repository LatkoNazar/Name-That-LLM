# ADR-004: Forbidden Hungarian Algorithm Override

**Status:** Accepted & Enforced (Blocked Heuristic)  
**Date:** 2026-11-17  
**Deciders:** Team / Coordinator, cv-auditor, data-analyzer

---

## Context & Problem
Several public Kaggle notebooks attempted to post-process test predictions using `scipy.optimize.linear_sum_assignment` (the Hungarian algorithm) across prompt clusters.
The underlying heuristic assumed that if a cluster has 18 passages, they must correspond to 18 distinct models, so assigning each model exactly once maximizes overall probability.

---

## Decision
**Strictly forbid and ban the Hungarian matching algorithm in all pipelines and inference paths.**

### Empirical Evidence:
- Applying Hungarian matching to test predictions dropped the Leaderboard score from **0.664 down to 0.639 (-0.025 absolute penalty)**.
- **Why it failed:** Test clusters contain mixed prompts where each prompt only has $k \approx 2$ models. Forcing an 18-way permutation constraint guarantees that 16 models in the cluster are assigned falsely, destroying valid predictions.

---

## Consequences
- **Invariant:** Predictions are made strictly via row-wise $\text{argmax}_m P_{\text{fused}}(m \mid x)$ without global permutation constraints.
