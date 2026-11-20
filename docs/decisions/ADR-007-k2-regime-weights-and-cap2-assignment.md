# ADR-007: k≈2-Regime Component Weights and Cap-2 Distinct Assignment

**Status:** Accepted
**Date:** 2026-11-20
**Deciders:** Team / Coordinator

---

## Context & Problem
The hidden test regime is $k \approx 2$ rows per prompt, while all CV optimization historically targeted full 18-rows-per-prompt context (`DEFAULT_COMPONENT_WEIGHTS` were tuned for k=18). Component ablations showed several components invert their value between regimes (e.g. `h4_wpca` −/+12pp, `dc` −7.6pp at cap-2).

ADR-004 forbade Hungarian matching after a cap-18 application dropped LB 0.664→0.639 — that failure came from forcing 18 distinct models onto clusters that actually contain ~2 models each.

## Decision
1. Ship `K2_COMPONENT_WEIGHTS` (`src/models/ensemble/multimodal_blend.py`, mirrored in `artifacts/k2_optimized_weights.json`): flat log-linear weights fitted by random search + Nelder-Mead directly on the k≈2 objective.
2. Ship `src/models/ensemble/assignment.py::distinct_assignment` — Hungarian applied **only within inferred cap-2 clusters** (`cluster_test_prompts(cap=2)`), enforcing pairwise distinctness consistent with the k≈2 regime. This does NOT contradict ADR-004: the ban covers global/permutation matching over large clusters; cap-2 matching enforces the documented test constraint.
3. `MultimodalFoldPipeline.predict_labels(k2_decode=True)` wires the decode end-to-end.

## Empirical Evidence (offline k≈2 replay, prompt-disjoint OOF)
- K2 weights vs production weights: **+2.0–2.9pp** balanced accuracy across seeds/protocols (0.652–0.660 vs 0.630–0.637), robust to inferred clusters and 20% singletons.
- Cap-2 distinct assignment: +0.2pp consistent.
- Trade-off (accepted): k18 BA −1.2pp, provider BA −3.3pp, weaker recalls on fable/glm-5.3-flash/gemini-3.7-flash — the optimum is regime-specific.

## Consequences
- Test submissions should use `K2_COMPONENT_WEIGHTS` + `k2_decode=True`.
- k18 CV reporting continues to use `DEFAULT_COMPONENT_WEIGHTS`/`fit_class_weights` — do not mix regimes.
- Invariant: distinct assignment is applied only to clusters of exactly 2 rows; larger inferred clusters are left to argmax.
