---
id: "009-cross-family-triangle-specialist"
title: "Cross-Family Confusion-Cluster Specialist (GLM x Fable Triangle)"
status: todo
mode: afk
blocked_by: []
spec: ""
---

# 009: Cross-Family Confusion-Cluster Specialist

## Motivation (Empirical Evidence)

Independent full-CV confusion matrix (`reports/confusion_matrices/independent_full__models__counts.csv`, 2026-11-20) shows the single largest error mass is NOT within-provider but a **cross-family style cluster**:

- `{glm-5.3, glm-5.3-flash, claude-fable-5}`: 164 intra-triangle errors + ~91 more GLM rows scattering into other Claudes (~19% of all errors).
- Fable's top-2 confusion targets are BOTH GLM models (30 + 29 of 125 errors), not its Claude siblings.
- Provider specialists cannot fix this: once a GLM row routes into the Claude branch, the correct label is unreachable.

Stylometric verification (official train.csv, per-class means) confirms a genuine style cluster — near-identical dense-prose profiles:

| model | emdash/1k | semicolon/1k | comma/1k | words/sent | TTR |
|---|---|---|---|---|---|
| glm-5.3 | 2.36 | 0.59 | 14.01 | 23.55 | 0.81 |
| glm-5.3-flash | 2.16 | 0.83 | 13.53 | 23.49 | 0.81 |
| claude-fable-5 | 2.14 | 0.55 | 14.19 | 24.41 | 0.81 |
| (contrast) gemini-3.7/3.8-flash | ~0.0 | ~0.35 | ~12 | ~23 | 0.84-0.86 |

## Vertical Slice Behavior (End-to-End)

A gated `TriangleSpecialist` Deep Module that:

1. Trains a dedicated classifier restricted to the 3 triangle classes (optionally + `claude-sonnet-5`, `claude-opus-5` as context/absorb classes) on official `train.csv` + filtered Open Pool rows of those classes.
2. Produces OOF probabilities over the triangle classes cached to `artifacts/oof/triangle_oof.parquet` (rows aligned to `train.csv` order).
3. Fuses into the ensemble via the existing LogSumExp probability-conserving combiner: on rows where ensemble top-2 mass concentrates in the triangle, redistribute probability mass toward the specialist's verdict.
4. Evaluated end-to-end: prompt-disjoint `StratifiedGroupKFold` on `prompt_id`, `val_balanced_accuracy` + `k2_balanced_accuracy` logged to MLflow.

## Layers Touched in This Slice

- **New module:** `src/models/specialists/triangle_specialist.py` (follow `BaseSpecialist` contract from `src/models/base.py`).
- **Feature reuse:** existing `extract_stylometry_matrix` (129 dense) + `MultiViewTfidfExtractor`; triangle separation likely needs fine-grained lexical/syntactic markers — consider char 4-6 grams and function-word frequencies before inventing new channels.
- **Training:** extend `scripts/train_specialists.py` (or new `scripts/train_triangle_specialist.py`) with `--extended_data` support identical to provider specialists.
- **Fusion:** `src/models/logsumexp_combiner` / tune weights via `scripts/tune_ensemble.py`.
- **Artifacts:** `artifacts/models/triangle/`, `artifacts/oof/triangle_oof.parquet` — never log weights to MLflow.
- **Model card:** `docs/models/triangle_specialist.md`.

## Seam Tests & Acceptance Criteria

- [ ] Specialist trains/saves/loads independently; no circular imports.
- [ ] OOF matrix shape `(2699, K_triangle)` aligned to train.csv string IDs.
- [ ] Triangle-internal BA (3-class recall on the 449 triangle rows) beats the current ensemble's triangle-internal BA by a meaningful margin (baseline: 99/449 correct = 0.22).
- [ ] Full-ensemble `val_balanced_accuracy` improves vs `prod_clean14/cls18_sharpened_sink` baseline BA 0.6861; improvement must survive `k2_balanced_accuracy` eval, not just k=18 CV.
- [ ] No regression on non-triangle classes (per-class recall diff |Δ| < 0.02 on classes outside the cluster).
- [ ] `./.agents/scripts/verify.sh --affected` passes; MLflow run logs `val_balanced_accuracy`, `k2_balanced_accuracy`, per-fold BAs.

## Negative Results Already Established (2026-11-20, do not retry blindly)

On the 449 triangle rows with prompt-disjoint GroupKFold CV:

- **Token-ID features under a shared tokenizer do NOT beat n-grams.** bag-of-token-IDs (Xenova/claude-tokenizer): BA 0.352; (zai-org/GLM-5.3-Flash): 0.356; word 1-2gram: 0.370; char 3-5gram: 0.372 — all near chance (0.333) for a dedicated 3-class problem.
- **Tokenizer-nativeness (fertility) signal is noise-level.** tokens/char ranks identically under o200k/claude/glm/qwen tokenizers; claude-vs-glm tpc ratio uniform ~1.026-1.030 across all 18 classes.
- **Conclusion:** absolute single-text features on 449 train rows are ~at chance. The specialist MUST leverage (a) Open Pool rows for the triangle classes (~12k each vs 150) and/or (b) pairwise within-prompt comparison (cross-encoder), not more feature engineering on single texts.
- **Pool data does NOT transfer (2026-11-20).** char-ngram LogReg trained on 13k pool triangle rows scores only 0.383 BA on official triangle rows (vs 0.44 within-pool CV) — pool generations for these classes are distribution-shifted or mislabeled. Pool augmentation for the triangle is likely harmful, not helpful.
- **Paired within-prompt signal exists but is modest (proper prompt-disjoint CV):** stylometric-diff LogReg: flash-vs-fable 0.604, glm5.3-vs-fable 0.570, **glm5.3-vs-glm5.3-flash 0.527 (~chance)**; tfidf-diff similar. Marker axis: Fable = hypotactic/conditional register (`if/when/which/without/once/each/its`); GLM = direct/explanatory (`because/you/are/can/could/not`), plus spaced em-dash ` — ` ~7x more frequent in GLM.
- **Open hypothesis:** glm-5.3 vs glm-5.3-flash resists every method tried — possibility that the API serves the same/very close checkpoint under both names should be considered; if so, the Bayes ceiling for this pair is ~0.5 and effort should go to fable-vs-glm only.

## Risks / Open Questions

- GLM-vs-Fable margin may be below stylometry resolution — if a linear specialist fails, consider pairwise cross-encoder replay (`scripts/train_pairwise_cross_encoder.py` pattern) restricted to the triangle.
- Gate threshold tuning: restrict fusion to rows where triangle mass ≥ θ to avoid contaminating clean predictions elsewhere.
- Gemini-flash asymmetric pair (3.7→3.8: 71 errors) and GPT-5.6 trio are the next clusters if this pattern validates — keep the specialist implementation generic enough to instantiate per-cluster.
