# Knowledge Base: ml-engineer

> **Protocol:** Signal only. Timestamp every finding `[YYYY-MM-DD HH:MM]`. Prune disproven/superseded facts to prevent legacy buildup.

## Validated Feature Channels
- `[2026-11-17 15:30]` `[FACT]` **Multi-View TF-IDF:** Word 1-3 grams (max_features=25,000) + Char 3-5 grams (max_features=40,000, case-sensitive).
- `[2026-11-17 15:40]` `[FACT]` **Stylometry Residuals:** 129 dense features (punctuation rates, em-dash count, TTR, Yule's K, sentence depth variance).
- `[2026-11-17 15:45]` `[FACT]` **Centering Transformation:** $\mathbf{x}_{\text{centered}} = \mathbf{x} - \bar{\mathbf{x}}_{\text{prompt}}$. Removes prompt topic variance, isolating pure model style.
- `[2026-11-17 16:30]` `[BENCHMARK]` **Stylometry & Centering Seam:** Dense matrix shape `(N, 129)` float32. Extraction throughput 4,837 texts/sec (0.21 ms/text). Vectorized `PromptCenteringTransformer.fit_transform` executes in 0.65 ms with 100.0% prompt-mean variance elimination ($3.03 \times 10^1 \to 2.86 \times 10^{-14}$) on multi-passage groups and >80% on test-time cosine clusters.

## Model Benchmarks (5-Fold Prompt-Disjoint CV)
| Model Architecture | 5-Fold BA (Macro Recall) | $k \approx 2$ BA | Lab Accuracy | Status |
| :--- | :--- | :--- | :--- | :--- |
| `TF-IDF + Calibrated Ridge` | 0.3104 | 0.3090 | 66.10% | Baseline |
| `TF-IDF + Logistic Regression` | 0.3289 | 0.3275 | 67.25% | Baseline |
| `Ridge + Logistic Blend + Re-Ranker` | 0.3504 | 0.3510 | 68.40% | Current Best |

## Implementation Invariants & Performance
- `[2026-11-17 15:35]` `[PERF]` Dense stylometry matrix must be computed via vectorized regex (`re.finditer`) or NumPy string operations. Avoid row-by-row `df.apply` in hot loops.
- `[2026-11-17 15:35]` `[INVARIANT]` Always preserve string IDs with leading zeros (`dtype=str`) for `id` and `prompt_id`.
- `[2026-11-17 15:50]` `[STORAGE]` Persist fitted models in `artifacts/models/<name>.joblib` and probability matrices in `artifacts/oof/<name>_oof.parquet`.
