# Knowledge Base: ml-engineer

> **Format Rule:** Bullets and compact tables only. Max 100 lines. No introductory prose.

## Validated Feature Channels
- **Multi-View TF-IDF:** Word 1-3 grams (max_features=25,000) + Char 3-5 grams (max_features=40,000, case-sensitive).
- **Stylometry Residuals:** 129 dense features (punctuation rates, em-dash count, TTR, Yule's K, sentence depth variance).
- **Centering Transformation:** $\mathbf{x}_{\text{centered}} = \mathbf{x} - \bar{\mathbf{x}}_{\text{prompt}}$. Removes prompt topic variance, isolating pure model style.

## Model Benchmarks (5-Fold Prompt-Disjoint CV)
| Model Architecture | 5-Fold BA (Macro Recall) | $k \approx 2$ BA | Lab Accuracy | Status |
| :--- | :--- | :--- | :--- | :--- |
| `TF-IDF + Calibrated Ridge` | 0.3104 | 0.3090 | 66.10% | Baseline |
| `TF-IDF + Logistic Regression` | 0.3289 | 0.3275 | 67.25% | Baseline |
| `Ridge + Logistic Blend + Re-Ranker` | 0.3504 | 0.3510 | 68.40% | Current Best |

## Implementation Notes & Gotchas
- `[PERF]` Dense stylometry matrix must be computed via vectorized regex (`re.finditer`) or NumPy string operations. Avoid row-by-row `df.apply` in hot inference loops.
- `[INVARIANT]` Always preserve string IDs with leading zeros (`dtype=str`) for `id` and `prompt_id`.
- `[STORAGE]` Persist fitted models in `artifacts/models/<name>.joblib` and probability matrices in `artifacts/oof/<name>_oof.parquet`.
