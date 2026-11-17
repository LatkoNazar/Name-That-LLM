# ADR-001: Strict Prompt-Disjoint Validation & $k \approx 2$ Multiplicity Law

**Status:** Accepted & Enforced  
**Date:** 2026-11-17  
**Deciders:** Team / Coordinator, cv-auditor, data-analyzer

---

## Context & Problem
In the Kaggle competition dataset:
- `train.csv` contains 2,699 samples generated across exactly 150 unique prompts ($k \approx 18$ models per prompt).
- The hidden test set contains ~4,000 samples across ~2,000 unseen prompts ($k \approx 2$ models per prompt).

If validation splits are done randomly (`StratifiedKFold` on model labels), passages sharing the same `prompt_id` appear in both train and validation sets. Because prompt topics (e.g. "Write a Python script to parse JSON", "Write a haiku about autumn") have overwhelming lexical overlap, models achieve ~0.85+ accuracy simply by memorizing the prompt topic rather than recognizing model author style.

Furthermore, even with prompt-disjoint grouping, evaluating validation folds where all 18 models are present simultaneously yields misleading ~0.72+ Balanced Accuracy scores that correlate poorly with the Public Leaderboard ($r=0.13$).

---

## Decision
1. **Prompt-Disjoint Grouping (`GroupKFold` on `prompt_id`):**
   - All CV splits must strictly partition by `prompt_id`. Zero prompts may ever cross the train/validation boundary.
   - All feature transformers (TF-IDF, Scalers, Topic Centering) must fit strictly on train folds and only transform validation folds.
2. **Realistic $k \approx 2$ Simulated Evaluation:**
   - In addition to standard macro recall, models must be evaluated using `simulate_k2_balanced_accuracy` (`src/metrics.py`), which randomly samples $k=2$ model responses per prompt across 50 Monte Carlo iterations.
   - This metric correlates with Public Leaderboard at **$r=0.91$** (compared to $r=0.13$ for standard $k=18$ CV).

---

## Consequences
- **Pros:** CV accurately mirrors hidden test distribution; zero false confidence; decisions optimize for real LB gains.
- **Cons:** Raw CV numbers appear lower (~0.36 vs ~0.72), which might confuse naive observers who don't understand the $k \approx 2$ test law.
