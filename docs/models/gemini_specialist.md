# Model Card: Gemini Specialist (`GeminiSpecialist`)

**Module:** `src/models/specialists/gemini_specialist.py`  
**Provider:** Google  
**Target Models (4):** `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`  
**Artifacts:** `artifacts/models/gemini_specialist/`  
**OOF Predictions:** `artifacts/oof/gemini_specialist_oof.parquet`

---

## 1. Motivation & Problem Solved
Google's Gemini models exhibit conversational phrasing, concise markdown structures, and distinct reasoning length distributions. Sibling discrimination separates the heavy reasoning model (`gemini-3.1-pro-preview`) from the speed-optimized flash versions (`gemini-3.6-flash`, `3.7-flash`, `3.8-flash`).

## 2. Features Used
- **129 Dense Stylometric Markers:**
  - Passage length and character-to-word ratio
  - Exclamation and question mark cadence
  - Vocabulary richness (Yule's $K$, Simpson's index)
  - Discourse markers and transition phrases
- **Centered TF-IDF Residuals**

## 3. Training & Validation
- Trained on 600 Google samples across 5 folds.
- 5-Fold Prompt-Disjoint Balanced Accuracy: **42.17%** (Chance = 25.00%).
- **+17.17% over chance.**
