---
id: "001-feature-and-topic-centering"
title: "Feature Engineering & Topic Centering Seam"
status: done
mode: afk
blocked_by: []
spec: ".agents/specs/2026-11-17-modular-ensemble-specialists.md"
---

# 001: Feature Engineering & Topic Centering Seam

## Vertical Slice Behavior (End-to-End)
Extracts a rich multi-channel stylometric representation (words, case-sensitive chars, punctuation rates, TTR, Yule's K, syntactic depth) and applies Prompt Mean Subtraction ($\mathbf{\mu}_{\text{prompt}}$ removal) to strip topic bias, returning a pure model-stylometry residual matrix for any given dataset.

## Layers Touched in This Slice
- **Data / Schema:** `src/features/`
- **Deep Module Facade:**
  - `src/features/stylometry.py`: Enhanced with `lexical_diversity(text)`, `syntactic_complexity(text)`, `extract_stylometry_matrix(texts)`.
  - `src/features/centering.py`: `PromptCenteringTransformer.fit_transform(X, prompt_ids)` and `transform(X)`.
- **Pipeline Integration:** `src/features/__init__.py` exposing clean public interfaces.

## Seam Tests & Acceptance Criteria
- [x] Unit tests in `tests/test_features.py` verify 3-channel extraction and centering behavior.
- [x] Centering eliminates topic signal: variance of prompt-mean vectors across models is reduced by >80%.
- [x] `./.agents/scripts/verify.sh --affected` passes with zero errors.
