# Architecture Decision Records (ADRs) & Model Documentation

This directory contains the permanent rationale, mathematical proofs, empirical evidence, and model specifications for the **Name-That-LLM** project.

Whenever a new model or structural decision is introduced, agents and engineers must record the decision here so the rationale is never lost.

## Table of Contents

### 1. Architecture Decisions (`docs/decisions/`)
- [ADR-001: Strict Prompt-Disjoint Validation & the $k \approx 2$ Multiplicity Law](file:///home/nazar/Projects/Name-That-LLM/docs/decisions/ADR-001-prompt-disjoint-validation-and-k2-law.md)
  - *Why standard CV gives fake 0.72+ scores ($r=0.13$ LB correlation) and why subsampled $k=2$ evaluation is mandatory ($r=0.91$ LB correlation).*
- [ADR-002: Topic Centering Transformation ($\mathbf{\mu}_{\text{prompt}}$ Removal)](file:///home/nazar/Projects/Name-That-LLM/docs/decisions/ADR-002-topic-centering-transformation.md)
  - *Why subtracting prompt centroids strips topic variance (>60%) and isolates model stylometric residuals.*
- [ADR-003: Modular Provider Specialists & LogSumExp Probability Invariance](file:///home/nazar/Projects/Name-That-LLM/docs/decisions/ADR-003-modular-provider-specialists-and-logsumexp.md)
  - *Why global models fail on sibling models (>80% of errors) and why local specialists under LogSumExp mass conservation solve it without breaking global confidence.*
- [ADR-004: Forbidden Hungarian Algorithm Override](file:///home/nazar/Projects/Name-That-LLM/docs/decisions/ADR-004-forbidden-hungarian-matching.md)
  - *Why linear sum assignment across clusters causes an immediate -0.025 LB drop.*
- [ADR-005: Sinkhorn-Knopp Matrix Balancing for Test-Time Class Marginal Correction](file:///home/nazar/Projects/Name-That-LLM/docs/decisions/ADR-005-sinkhorn-knopp-matrix-balancing.md)
  - *Soft iterative matrix balancing solving class-prior mismatch for Balanced Accuracy.*

### 2. Model Cards & Registry (`docs/models/`)
- [Base Models (Ridge & Logistic Regression)](file:///home/nazar/Projects/Name-That-LLM/docs/models/base_models.md)
- [Claude Specialist](file:///home/nazar/Projects/Name-That-LLM/docs/models/claude_specialist.md)
- [GPT Specialist](file:///home/nazar/Projects/Name-That-LLM/docs/models/gpt_specialist.md)
- [Gemini Specialist](file:///home/nazar/Projects/Name-That-LLM/docs/models/gemini_specialist.md)
- [GLM Specialist](file:///home/nazar/Projects/Name-That-LLM/docs/models/glm_specialist.md)
- [LogSumExp Combiner & Tuned Ensemble](file:///home/nazar/Projects/Name-That-LLM/docs/models/logsumexp_combiner.md)
- [Two-Stage Prompt-Contrastive QLoRA & Multi-Depth WPCA](file:///home/nazar/Projects/Name-That-LLM/docs/models/two_stage_qlora.md)
