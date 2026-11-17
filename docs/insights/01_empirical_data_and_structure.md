# Empirical Data & Structural Insights (`docs/insights/01_empirical_data_and_structure.md`)

> **Knowledge Base Status:** Audited & Verified (DDD Posture)  
> **Source:** `data/raw/train.csv` (2,699 rows, 150 unique prompts), `test.csv` (3 rows)

---

## 1. The Hidden Test Multiplicity Law ($k \approx 2$)

- **Train vs Test Discrepancy:**
  - `train.csv` has **$k = 18$ models per prompt** ($2,699 \approx 150 \times 18$).
  - Hidden `test.csv` has **~4,000 rows across ~2,000 unseen prompts**, meaning **$k \approx 2$ candidate models per prompt**.
- **The CV Trap ($r = 0.13$ vs $r = 0.91$):**
  - Evaluating CV on full $k = 18$ groups yields deceptively high Balanced Accuracy ($>0.72$), but correlates terribly with the Public Leaderboard ($r = 0.13$).
  - Simulating $k = 2$ subsampling (`src/metrics.py:simulate_k2_balanced_accuracy`) gives a realistic score (~$0.35 - 0.40$) that correlates with LB at $r = 0.91$.
- **Hazard Alert (Hungarian Algorithm Forbidden):**
  - Applying `scipy.optimize.linear_sum_assignment` across prompt clusters assuming 18 distinct models drops LB from 0.664 to 0.639 (-0.025). Test clusters contain mixed prompts with only 2 models each.

---

## 2. Error Breakdown: Lab Accuracy vs Sibling Confusion

- Baseline multi-view TF-IDF + Ridge achieves **~67.25% Lab Classification Accuracy**.
- **Over 80% of all misclassifications occur between sibling models of the same lab**:
  - `Anthropic`: `claude-opus-4-6` vs `claude-opus-4-8` vs `claude-sonnet-5` vs `claude-fable-5`
  - `OpenAI`: `gpt-5.6-luna` vs `gpt-5.6-sol` vs `gpt-5.1`
  - `Google`: `gemini-2.5-pro` vs `gemini-2.5-flash` vs `gemini-3.0-pro`
  - `Zhipu`: `glm-5.3` vs `glm-5.3-flash`
- **Architectural Solution:** Provider Specialists re-ranking sibling models under **LogSumExp Probability Conservation**:
  $$\sum_{m \in \text{Lab}} P(y=m \mid x) = P(\text{Lab} \mid x)$$

---

## 3. Topic Entanglement & Centering

- Each text embedding or TF-IDF vector $\mathbf{x}_{i}$ decomposes into:
  $$\mathbf{x}_{i} = \mathbf{\mu}_{\text{topic}} + \mathbf{\epsilon}_{\text{model}}$$
- Because prompts are diverse (coding, creative writing, reasoning), $\mathbf{\mu}_{\text{topic}}$ dominates stylometric signal.
- **Centering Transformation:** Subtracting prompt cluster centroids $\bar{\mathbf{x}}_{\text{prompt}}$ strips topic variance, boosting model-style macro recall.

---

## 4. Stylometric Fingerprints Cheat-Sheet for `ml-engineer`

| Feature Category | High-Value Markers | Distinguishing Power |
| :--- | :--- | :--- |
| **Punctuation** | Em-dash `—`, en-dash `–`, semicolons `;`, colons `:` | Separates Anthropic (loves `—`) from OpenAI/Google |
| **Lexical Diversity** | Type-Token Ratio (TTR), Yule's Characteristic $K$, Simpson's Index | Separates reasoning models from speed/flash variants |
| **Code Formatting** | Backtick triple blocks ` ``` `, explicit language tags | Separates coder variants (`qwen-2.5-coder`) |
| **Syntax Depth** | Sentence length variance, subordinating conjunctions (`because`, `although`, `whereas`) | Differentiates large Opus from Sonnet/Haiku |
