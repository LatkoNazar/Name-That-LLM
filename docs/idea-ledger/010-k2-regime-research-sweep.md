---
id: "010-k2-regime-research-sweep"
title: "Research Sweep: k2-Regime Weights, Priorities & Component Portfolio"
status: in_progress
mode: afk
blocked_by: []
spec: ""
---

# 010: k2-Regime Research Sweep

## Context

Proven headroom lives in the **k≈2 inference gap**: prod_clean14 hits 0.686 full-context CV but ~0.57 on cap-2 replay. All per-class cluster ceilings are mapped (ticket 009). This ticket is the running ledger for the idea sweep on weights/priorities/approaches — every idea gets evaluated and marked VALIDATED / REJECTED / OPEN.

## Idea Ledger (2026-11-20)

### VALIDATED
1. **k2-regime component reweighting — FULL PIPELINE.** `scripts/k2_sweep.py` replicates prod (fold-fitted class_weights / flat weights + OQM arbiter + spec reweights + batch Sinkhorn) and evaluates on k≈2 draws:
   - prod replica: k2 BA 0.630-0.634 (3 seeds) | **optimized flat weights: 0.653-0.657 (+2.0-2.7pp, robust across seeds)**
   - Saved: `artifacts/k2_optimized_weights.json` (h8_rd .367, op18 .208, sc .115, cross_deberta .111, h4_rd .047, gauss_d .047, deberta .026, qlora .026, cross_mb .022, dc .014, h4_wpca .012, ~0 else)
   - REGIME DIVERGENCE: same weights lose −1.2pp at k18 (0.6724 vs 0.6846) and −3.3pp provider BA — the optimum is regime-specific; choose per target metric.
   - Row-level precursor agreed directionally (rd/wpca up, deberta/single down).
2. **Hard per-prompt Hungarian assignment (distinct models per cluster): +0.2pp** consistent at k2 — cheap decode-time win.
3. Sinkhorn grid on draw-batch (~300 rows): w 0-0.6, tau 0.8-2.5 → flat ~0.635 ±0.002. Keep prod defaults (0.45/1.8).
4. judge_weight / specialist_weight grid: neutral (0.632-0.636) — keep 0.20/0.45.
5. reg_delta (per-class weight fit): 0.25 ≥ 0.12 by ~+0.2pp (borderline).
6. Singleton-20% draws: k2-weights still +1.5pp vs prod — gain survives singletons.


7. **Realistic replay with INFERRED clusters (cluster_test_prompts on drawn texts, cap=2):** k2-weights still **+2.9pp** (0.665 vs 0.636 prod, thr 0.035/0.2 identical). Cluster inference at cap2 = 99% pair precision — the gain is NOT an artifact of free cluster labels. With 20% singletons + inferred clusters: best 0.658 vs prod 0.637.
8. **Per-regime blending — REJECTED.** prod-weights-on-singletons + best-weights-on-pairs = 0.6575 vs pure best 0.6579 — no gain; pair-regime weights don't hurt singletons enough to matter.

### REJECTED (this sweep)
- Per-regime (pair vs singleton) blending: no delta over pure k2-weights.
- Sinkhorn w/tau retuning on draw-batch: flat plateau.
- judge_weight / specialist_weight: neutral at k2.

9. **Nelder-Mead refinement (log-weight reparam, true-pair draws):** +0.5pp on opt draws, +0.2pp held-out — optimum confirmed near-flat. Refined on realistic protocol (inferred clusters + 20% singletons, precomputed cluster labels): converged to same vector. Weights exhausted at **realistic k2 ≈ 0.652-0.660** vs prod 0.63-0.637.

### REJECTED (this sweep)
- Per-regime (pair vs singleton) blending: no delta over pure k2-weights.
- Sinkhorn w/tau retuning on draw-batch: flat plateau.
- judge_weight / specialist_weight: neutral at k2.
- **Pair-aware meta re-ranker** (LogReg on [lg_i, lg_mate, diff, top3] trained in k2 regime): row BA 0.642 but blending monotonically hurts (alpha>0 → worse) — pair interaction already captured by Hungarian decode.
- **Per-class logit bias** (18-param NM on k2 draws): converges to 0 — flat.
- **New OOF components** (coordinate weight scan, all rejected — redundant with h8_rd/sc):
  - bpe6_svc/cl_svc/gl_svc/dc_for (solo k2 0.49-0.49) — all get weight 0 on top of blend.
  - word_nb/cl_nb/gl_nb/bpe6_nb_cal — weight 0.
  - Sparse arbiter projections (glm_claude_6way, kimi_4way, glm_fable_kimi_4way) + bpe_* spec arrays — weight ~0 (kimi_4way +0.001 noise).
  - train_distributions features (X_intr/X_markov/X_qwen/X_gpt2/X_cross/X_cp → LogReg OOF): solo 0.12-0.36 — too weak.
  - **qwen3_8b_multidepth LDA** (layers 2/8/14): row BA 0.36-0.41; layer_8 injection strictly hurts (0.658→0.579 at a=0.1) — correlated noise.
- **deberta_large/gemma4/lora fold preds**: no val_idx, cannot align to rows — unusable (not a method rejection, an artifact defect).

### STATE (2026-11-20 end of CPU sweep)
- Best realistic k2 (inferred clusters + singletons + Hungarian): **~0.66** vs prod ~0.635-0.637.
- k2 confusion is now dominated by PROVEN ceilings: glm/fable triangle (recall 0.33-0.35, ceiling ~0.4), gemini 3.7↔3.8 (143+122 errors, sibling ceiling), gpt-5.6 trio (sol 0.49).
- CPU component space exhausted. Remaining headroom requires NEW trained components (GPU): e.g., pair-diff cross-encoder, fresh specialist fine-tunes, or new embedding extractors.

### STILL OPEN
10. ~~Verify on true submission pipeline~~ — INTEGRATED: `K2_COMPONENT_WEIGHTS` in `multimodal_blend.py`, `src/models/ensemble/assignment.py::distinct_assignment`, `MultimodalFoldPipeline.predict_labels(k2_decode=True)`, ADR-007, weights JSON updated to refined vector. Submission itself deferred by user.
11. Provider-BA-optimized weight vector if provider metric ever matters (mix 0.5 = 0.792 provider BA).
12. GPU-allowed follow-ups: pair-diff cross-encoder on OOF pairs; qwen3_8b multidepth fine-tune (LDA on frozen embeddings failed).


### REJECTED (with evidence)
- Tokenizer-nativeness features (fertility/token-IDs): ~chance (ticket 009).
- Pool augmentation for triangle/gemini-flash/gpt56 clusters: distribution shift, transfers 0.38-0.53 vs ensemble 0.62-0.67.
- Proxy-class confusion features (opus-4-8 AUC 0.59): same ~0.55 signal rediscovered, adds ~nothing on fusion (+0.001).
- Prior-boost on gemini-3.7-flash absorption: +0.002 max — not a prior problem, genuine feature overlap.
- Similarity-fingerprint / hubness (within-prompt proximity): 0.43 BA at k=17 but ~0.34 at k=2 — context-starved, unusable at test regime.
- Linear kimi×gpt5.5 pair specialist fusion: better standalone (0.71) but net ~0 after gating; confusion-group reweighting already covers it in prod.

## Acceptance Criteria
- [ ] Each OPEN idea gets a logged MLflow/report verdict.
- [ ] Candidate weight vector (idea 1) evaluated through full prod pipeline with `k2_balanced_accuracy` reported; adopt if Δ ≥ +0.005 vs prod_clean14/cls18_sharpened_sink (0.6861 baseline on its protocol).
- [ ] Update `docs/insights/` with timestamped findings; prune superseded claims.

### EXTERNAL REF: public 0.70 pipeline (lightningv08, via asteriospanoras error-map nb)
- Stack: LoRA readouts Qwen3-14B/8B + Qwen2.5-14B + Llama-3.1-8B, Qwen3-Embedding-8B expert, ATLAS/spectral/SVC/Gaussian heads, Qwen3.8-27B LoRA -> weighted logit blend.
- Custom: GLM-5.3 + GLM-5.3-Flash MODEL LIKELIHOOD on 15% of texts (90k token positions) — attacks our triangle cluster. This is the native-artifact hypothesis at full-model scale (tokeniser-level version rejected in ticket 009; model-level works).
- Sibling residual = our spec layer; "soft typography" forbidden-label x0.15 = our Hungarian (verified: soft vs hard = 0.6588 vs 0.6594, parity).
- Conclusion: our architecture matches; the ~4pp delta is big-LoRA donors + GLM model-likelihood channel — all GPU.
- GPU PRIORITY #1: GLM-5.3/GLM-5.3-Flash text-likelihood scorer for the triangle (~20% of error mass, our ceiling 0.35-0.4).
