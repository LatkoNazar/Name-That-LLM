# Knowledge Base: cv-auditor

> **Format Rule:** Bullets and compact tables only. Max 100 lines. No introductory prose.

## Non-Negotiable CV Invariants
- `[LEAK-GATE]` All splits MUST be prompt-disjoint (`GroupKFold(n_splits=5)` on `prompt_id`). Any shared `prompt_id` across train/val is an immediate rejection.
- `[FIT-SEAM]` Vectorizers, scalers, and target encodings must ONLY be fitted on the train fold (`fit_transform` on train, `transform` on val).
- `[METRIC-SEAM]` Official competition metric is Balanced Accuracy (macro-averaged recall). Always evaluate both standard CV and simulated $k \approx 2$ subsampling (`src/metrics.py:simulate_k2_balanced_accuracy`).

## Blocked Approaches (Hall of Shame)
| Approach | Theoretical Flaw | Empirical Impact |
| :--- | :--- | :--- |
| `Hungarian Override (linear_sum_assignment)` | Assumes 18 distinct models in test clusters; reality is $k \approx 2$ models per prompt. | Drops LB score by -0.025 (0.664 -> 0.639). |
| `Global TF-IDF fit before K-Fold` | Leaks vocabulary frequency and document counts across folds. | Over-estimates CV by +0.08 BA without LB gain. |
| `Label casting to float/int` | Strips leading zeros from prompt and sample IDs (`0012` -> `12`). | Breaks Kaggle submission checker and parquet merge. |

## Audit Checklist for Merges
- [ ] No `prompt_id` overlap between `train_idx` and `val_idx`.
- [ ] No row-by-row iteration in hot inference paths.
- [ ] Public interface exposed through `src/<module>/__init__.py`.
- [ ] Fast check `./.agents/scripts/verify.sh --affected` passes with zero warnings.
