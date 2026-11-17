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
- `[2026-11-17 17:08]` `[BENCHMARK]` OptunaEnsembleTuner (mode: low, 25 trials, seed=42) on 5-Fold Prompt-Disjoint CV:
  - Baseline (equal Ridge + Logistic blend): 0.3211 BA, 0.3208 realistic $k \approx 2$ BA.
  - Tuned LogSumExp Ensemble: **0.3642 BA** (+0.0430) and **0.3689 realistic $k \approx 2$ BA** (+0.0481).
  - Best trial (#22) params: `ridge_weight: 0.2893`, `logistic_weight: 0.7107`, `temperature_global: 1.5372`, `temperature_specialist: 1.9479`, `alpha_claude: 0.3584`, `alpha_gpt: 0.1573`, `alpha_gemini: 0.0872`, `alpha_glm: 0.1160`.
- `[2026-11-17 17:08]` `[FACT]` Claude specialist delivers the strongest sibling discriminability residual ($\alpha=0.3584$), followed by GPT ($\alpha=0.1573$) and GLM ($\alpha=0.1160$), while Gemini requires lighter residual blending ($\alpha=0.0872$). Provider mass conservation is verified to machine precision (<1e-12).
