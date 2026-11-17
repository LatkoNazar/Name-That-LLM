# Knowledge Base: hpo-optimizer

> **Format Rule:** Bullets and compact tables only. Max 100 lines. No introductory prose.

## Probability Conservation Math (LogSumExp Invariance)
- **Invariant:** Specialist local predictions must re-rank within family while conserving total lab probability:
  $$\sum_{m \in \text{Lab}} P(y=m \mid x) = P(\text{Lab} \mid x)$$
- Implementation: Compute lab mass $P_{\text{lab}} = \sum_{m \in \text{Lab}} P_{\text{global}}(m)$. Specialist produces local logits $\mathbf{z}_{\text{spec}}$. Softmax produces local probabilities $\mathbf{p}_{\text{spec}}$. Combined probabilities are $P_{\text{final}}(m) = P_{\text{lab}} \times \mathbf{p}_{\text{spec}}(m)$.

## Optuna Study Budgets & Search Spaces
| Parameter | Range | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `temperature_global` | `[0.5, 2.0]` | `1.0` | Calibrates baseline probability sharpness |
| `temperature_specialist` | `[0.5, 2.0]` | `1.0` | Calibrates local sibling confidence |
| `ridge_weight` | `[0.0, 1.0]` | `0.4` | Blend weight between Ridge and Logistic |
| `logistic_weight` | `1.0 - ridge_weight` | `0.6` | Complementary blend weight |

## Best Study Results
- `[BENCHMARK]` Baseline blend + raw specialist re-ranking: 0.3504 BA.
- Target with temperature calibration & Optuna tuning: >0.3800 BA.
