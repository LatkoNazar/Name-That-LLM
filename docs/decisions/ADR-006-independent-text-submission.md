# ADR-006 Independent text submission

## Context

Competition input provides the response text and its ID. Prompt relationships have to be inferred. On the 300-row comparison draw, using fewer responses at prediction time materially reduced the reported Balanced Accuracy of the contextual ensemble.

## Decision

Expose an independent submission pipeline through `ntl submit --pipeline independent`. Train style projections with known prompt groups, then classify each response from its own features. Keep calibration per row so batch composition and ordering do not affect the classifier. Use the existing Open Pool and Qwen feature extractors to reproduce the tested blend.

## Consequences

The pipeline works with a single response or a batch of unrelated responses. Training can reuse embeddings from the original training data. Test embeddings need the pinned Qwen checkpoints. The paired ensemble remains a separate comparison when evaluating whether inferred neighbors help. [Model card](../models/independent_text.md)
