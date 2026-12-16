---
id: "008-native-tokenizer-hierarchical-router"
title: "Native Tokenizer Hierarchical Router and Sibling Fusion"
status: completed
mode: afk
blocked_by: []
spec: ".agents/specs/2026-11-18-native-tokenizer-hierarchical-routing.md"
---

# 008: Native Tokenizer Hierarchical Router and Sibling Fusion

## Vertical Slice Behavior (End-to-End)
Builds a hierarchical two-stage classification engine:
1. Stage 1 extracts subword n-grams and compression ratios using provider-native tokenizers (OpenAI o200k, Google SentencePiece, Qwen BPE) and routes each passage to its family distribution.
2. Stage 2 executes within-family specialists to resolve sibling twins.
3. Conserves total probability mass and produces full 18-class output probabilities.

## Layers Touched in This Slice
- **Feature Extraction:** `src/features/native_tokenizers.py` supporting fast BPE and SentencePiece tokenization.
- **Deep Module Facade:** `src/models/hierarchical_router.py` exposing `HierarchicalTokenizerRouter`.
- **Unit & Seam Tests:** `tests/test_hierarchical_router.py` verifying probability summing, routing correctness, and execution speed.

## Seam Tests & Acceptance Criteria
- [x] `NativeTokenizerExtractor` transforms text batches into multi-view token arrays in <5 seconds.
- [x] `HierarchicalTokenizerRouter` predicts 18-class probability distributions strictly summing to 1.0.
- [x] Unit tests pass with 0 errors via `pytest tests/test_hierarchical_router.py`.
- [x] Full project verification passes cleanly via `./.agents/scripts/verify.sh --full`.
- [x] Evaluated in multi-view blend: achieves 37.43% Val BA and 38.03% Simulated Public LB (k~2) on Fold 0.
