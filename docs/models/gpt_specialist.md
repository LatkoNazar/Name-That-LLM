# Model Card: GPT Specialist (`GPTSpecialist`)

**Module:** `src/models/specialists/gpt_specialist.py`  
**Provider:** OpenAI  
**Target Models (5):** `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`  
**Artifacts:** `artifacts/models/gpt_specialist/`  
**OOF Predictions:** `artifacts/oof/gpt_specialist_oof.parquet`

---

## 1. Motivation & Problem Solved
OpenAI frontier models have minimal punctuation quirks (low em-dash count, neutral tone, bullet lists with bold headers). Distinguishing `gpt-5.6-luna` from `gpt-5.6-sol` requires examining lexical variety, code-block syntax, and vocabulary richness.

## 2. Features Used
- **129 Dense Stylometric Markers:**
  - Code block backtick frequency and indentation style
  - Vocabulary breadth (Hapax Legomena ratio, root TTR)
  - Number of bullet list items and formatting tokens
  - Function word frequencies (prepositions and articles)
- **Centered Spectral TF-IDF Components**

## 3. Training & Validation
- Trained on 750 OpenAI samples across 5 folds.
- 5-Fold Prompt-Disjoint Balanced Accuracy: **45.33%** (Chance = 20.00%, Global model on this family = 39.20%).
- **+25.33% over chance, +6.13% over global model.**
