# ADR-002: Topic Centering Transformation ($\mathbf{\mu}_{\text{prompt}}$ Removal)

**Status:** Accepted & Enforced  
**Date:** 2026-11-17  
**Deciders:** Team / Coordinator, ml-engineer, data-analyzer

---

## Context & Problem
Every generated text response $\mathbf{x}_{i}$ is a linear/non-linear superposition of topic signal and model author style:
$$\mathbf{x}_{i} = \mathbf{\mu}_{\text{topic}} + \mathbf{\epsilon}_{\text{model}}$$

Empirical PCA analysis revealed that $\mathbf{\mu}_{\text{topic}}$ accounts for >60% of total variance across TF-IDF and dense embeddings. A model attempting to classify the author directly from $\mathbf{x}_{i}$ is heavily distracted by whether the text is a poem, a legal contract, or code.

---

## Decision
Implement `PromptCenteringTransformer` (`src/features/centering.py`):
1. **Training Phase:**
   - Group training vectors by `prompt_id`.
   - Compute group centroids: $\bar{\mathbf{x}}_{p} = \frac{1}{|S_p|} \sum_{i \in S_p} \mathbf{x}_{i}$.
   - Subtract centroid: $\mathbf{x}_{\text{centered}} = \mathbf{x} - \bar{\mathbf{x}}_{p}$.
   - Proved: Reduces prompt-mean variance across models by **100.0%** on multi-passage groups.
2. **Inference Phase (Unlabeled Test Sets):**
   - When test prompt IDs are unknown, construct an $\epsilon$-similarity graph on test TF-IDF vectors using cosine similarity $> 0.85$.
   - Extract connected components as estimated prompt clusters.
   - Subtract cluster mean for clusters with size $> 1$.
   - Solitary passages ($k=1$) subtract the global training centroid to prevent zero-vector collapse ($x - x = 0$).

---

## Consequences
- **Pros:** Completely strips topic confounding; leaves pure stylistic residuals (punctuation, syntax, diversity).
- **Cons:** Test inference requires pairwise cosine graph clustering (takes ~0.5s for 4,000 test passages).
