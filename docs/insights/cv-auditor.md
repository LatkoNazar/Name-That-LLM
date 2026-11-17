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
- [x] No `prompt_id` overlap between `train_idx` and `val_idx`.
- [x] No row-by-row iteration in hot inference paths.
- [x] Public interface exposed through `src/<module>/__init__.py`.
- [x] Fast check `./.agents/scripts/verify.sh --affected` passes with zero warnings.

## Audit Log
- `[2026-11-17 16:35]` `[AUDIT]` Ticket 001 (`feat/001-feature-and-topic-centering`): APPROVED. Prompt-disjointness verified; test-time inference operates via dynamic cosine graph clustering without train prompt leakage. Solitary prompts ($k=1$) preserved without zero-collapse. String IDs preserve leading zeros (`dtype=str`). Vectorized group centering completes 5,000 samples in <0.01s. Public facade exposed cleanly in `src/features/__init__.py`. Affected verification passed.
- `[2026-11-17 16:55]` `[AUDIT]` Ticket 002 (`feat/002-modular-provider-specialists`): APPROVED. 5-fold prompt-disjointness strictly verified (`GroupKFold` on `prompt_id`). All transformers (StandardScaler, MultiViewTfidfExtractor, TruncatedSVD, PromptCenteringTransformer) fit strictly on train folds without test/val fold leakage. OOF probability matrices cached to `artifacts/oof/<provider>_oof.parquet` with strictly preserved string IDs (`dtype=str`). Clean Deep Module contract with serialization preservation. Anti-slop and Hungarian algorithm restrictions upheld. Affected verification passed.
- `[2026-11-17 17:15]` `[AUDIT]` Ticket 003 (`feat/003-logsumexp-combiner-and-optuna-tuner`): APPROVED. Exact probability conservation verified mathematically and empirically (<1e-12 drift); all row probabilities strictly sum to 1.0 without NaNs or Infs. Optuna Bayesian tuning operates strictly on 5-fold prompt-disjoint OOF predictions without in-sample leakage. Multi-mode search budgets ('low': 25, 'medium': 75, 'high': 200) verified. Realistic k≈2 simulated metric properly targeted, lifting BA by +0.0430 (0.3211 -> 0.3642) and k≈2 BA by +0.0481 (0.3208 -> 0.3689). Hungarian matching strictly absent. String IDs preserve leading zeros. Public facade exposed cleanly in src/models/__init__.py and src/models/ensemble/__init__.py. Affected and full tests pass cleanly.
- `[2026-11-17 17:28]` `[AUDIT]` Ticket 004 (`feat/004-inference-and-kaggle-submission`): APPROVED. End-to-end inference and Kaggle submission pipeline verified. String IDs with leading zeros strictly preserved (`dtype=str`) across `src/inference.py`, `scripts/make_submission.py`, `scripts/validate_submission.py`, and `notebooks/02_kaggle_submission.ipynb`. Parquet columns strictly verified as `['id', 'model']` with zero null/empty values and 100% adherence to the 18 valid competition model labels. Zero Hungarian matching or 18-way permutation overrides used. Complete offline execution verified (<25s execution on test split, ~16s extrapolated CPU budget on ~4,000 hidden test samples). Clean public facade exposed in `src/__init__.py`. Full verification loop passed cleanly.
