# Model Card: Claude Specialist (`ClaudeSpecialist`)

**Module:** `src/models/specialists/claude_specialist.py`  
**Provider:** Anthropic  
**Target Models (5):** `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`  
**Artifacts:** `artifacts/models/claude_specialist/`  
**OOF Predictions:** `artifacts/oof/claude_specialist_oof.parquet`

---

## 1. Motivation & Problem Solved
Anthropic models share distinctive family traits (e.g. heavy use of em-dashes `—`, semicolons, structured headers, balanced caveats). The global model easily identifies them as Anthropic, but constantly confuses `claude-opus-4-6` vs `4-8` or `sonnet-5` vs `fable-5`.

`ClaudeSpecialist` isolates the Anthropic subset and trains exclusively to separate these 5 sibling models.

## 2. Features Used
- **129 Dense Stylometric Markers:**
  - Em-dash frequency per 1k characters
  - Punctuation cadence (semicolon and colon rates)
  - Type-Token Ratio (TTR) and Yule's Characteristic $K$
  - Sentence length standard deviation (syntactic depth)
  - Subordination clause connectors (`because`, `although`, `whereas`, `furthermore`)
- **Centered TF-IDF Residuals (Truncated SVD: 64 components)**

## 3. Training & Validation
- Trained on 750 Anthropic samples (150 per model) across 5 folds.
- 5-Fold Prompt-Disjoint Balanced Accuracy: **49.11%** (Chance = 20.00%, Global model on this family = 46.43%).
- **+29.11% absolute improvement over random chance.**
