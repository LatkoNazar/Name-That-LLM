# Model Card: LogSumExp Combiner & Tuned Ensemble

**Module:** `src/models/ensemble/combiner.py`, `src/models/ensemble/tuner.py`  
**Configuration File:** `reports/optuna_study.json`  
**Pipeline Integration:** `src/inference.py:ModularInferencePipeline`

---

## 1. Mathematical Formulation
Let $\mathcal{M}$ be the set of 18 candidate models, partitioned into provider families $\mathcal{F}_k$ (Anthropic, OpenAI, Google, Zhipu, Moonshot, Qwen).

1. **Global Base Prediction:**
   $$P_{\text{base}}(m \mid x) = w_{\text{ridge}} P_{\text{ridge}}(m \mid x) + w_{\text{logistic}} P_{\text{logistic}}(m \mid x)$$
2. **Provider Mass Calculation:**
   For each provider family $\mathcal{F}_k$:
   $$M_k = \sum_{m \in \mathcal{F}_k} P_{\text{base}}(m \mid x)$$
3. **Local Specialist Softmax with Temperature Scaling:**
   Specialist produces logits $\mathbf{z}_{\text{spec}}$ or probabilities $\mathbf{p}_{\text{spec}}$. Logits are scaled by $T_{\text{spec}}$ and base probabilities by $T_{\text{global}}$:
   $$\tilde{p}_{\text{fused}}(m) = (1 - \alpha_k) \left( \frac{P_{\text{base}}(m)}{M_k} \right)^{1/T_{\text{global}}} + \alpha_k \left( P_{\text{spec}}(m) \right)^{1/T_{\text{spec}}}$$
4. **LogSumExp Probability Mass Conservation Invariant:**
   The normalized local probabilities are re-scaled by the exact provider mass $M_k$:
   $$P_{\text{final}}(m \mid x) = M_k \times \frac{\tilde{p}_{\text{fused}}(m)}{\sum_{m' \in \mathcal{F}_k} \tilde{p}_{\text{fused}}(m')}$$
   This mathematically guarantees:
   $$\sum_{m \in \mathcal{F}_k} P_{\text{final}}(m \mid x) \equiv \sum_{m \in \mathcal{F}_k} P_{\text{base}}(m \mid x)$$
   and
   $$\sum_{m \in \mathcal{M}} P_{\text{final}}(m \mid x) = 1.0$$

---

## 2. Optimal Optuna Hyperparameters (`reports/optuna_study.json`)
Discovered via 25 Bayesian optimization trials (`TPESampler(seed=42)`):
- `ridge_weight`: **0.2893**
- `logistic_weight`: **0.7107**
- `temperature_global`: **1.5372**
- `temperature_specialist`: **1.9479**
- Provider Residual Factors $\alpha$:
  - `claude`: **0.3584**
  - `gpt`: **0.1573**
  - `gemini`: **0.0872**
  - `glm`: **0.1160**

---

## 3. Benchmark Comparison (5-Fold Prompt-Disjoint CV)
| Pipeline Stage | Balanced Accuracy | Hidden Test ($k \approx 2$) BA |
| :--- | :---: | :---: |
| Global Base Blend (Ridge + Logistic) | 0.3211 | 0.3208 |
| **LogSumExp Specialist Ensemble** | **0.3642** (+4.30%) | **0.3689** (+4.81%) |
