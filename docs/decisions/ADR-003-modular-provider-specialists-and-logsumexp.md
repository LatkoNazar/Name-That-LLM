# ADR-003: Modular Provider Specialists & LogSumExp Probability Invariance

**Status:** Accepted & Enforced  
**Date:** 2026-11-17  
**Deciders:** Team / Coordinator, ml-engineer, hpo-optimizer

---

## Context & Problem
Analysis of baseline confusion matrices revealed an asymmetrical error structure:
1. **Global Lab Accuracy is strong:** The baseline models achieve ~67-70% accuracy at predicting which lab generated the text (Anthropic vs OpenAI vs Google vs Zhipu).
2. **Within-family confusion is severe:** Over 80% of all classification errors occur between sibling models of the same lab:
   - `claude-opus-4-6` vs `claude-opus-4-8` vs `claude-sonnet-5`
   - `gpt-5.6-luna` vs `gpt-5.6-sol` vs `gpt-5.5`
   - `gemini-3.6-flash` vs `gemini-3.7-flash`
   - `glm-5.3` vs `glm-5.3-flash`

A monolithic global 18-class classifier struggles to balance broad lab differences with the minute stylistic nuances separating sibling models.

---

## Decision
1. **Decoupled Provider Specialists (`src/models/specialists/`):**
   - Implement 4 independent Deep Modules: `ClaudeSpecialist` (5 models), `GPTSpecialist` (5 models), `GeminiSpecialist` (4 models), `GLMSpecialist` (2 models).
   - Each specialist is trained exclusively on its lab's data using 129 fine-grained stylometric features (TTR, Yule's K, sentence depth variance, clause subordination, punctuation frequencies).
2. **LogSumExp Probability Conservation Invariant (`src/models/ensemble/combiner.py`):**
   - A specialist is strictly forbidden from changing the total probability assigned to its lab by the global model:
     $$\sum_{m \in \text{Lab}} P_{\text{fused}}(m \mid x) \equiv \sum_{m \in \text{Lab}} P_{\text{global}}(m \mid x)$$
   - The specialist's role is solely to **re-distribute** that fixed probability mass among the sibling models using temperature-scaled softmax fusion.
   - Non-specialist models (`kimi-k3`, `qwen3.8-max`) remain untouched.

---

## Consequences
- **Pros:** Global confidence is never degraded; sibling errors are corrected; lifts Balanced Accuracy by **+4.30% absolute** (`0.3211` $\to$ `0.3642`) and $k \approx 2$ BA by **+4.81%** (`0.3208` $\to$ `0.3689`).
- **Pros:** Modular codebase: can retrain or improve one specialist (e.g. `claude_specialist.py`) without modifying or refitting any other model!
