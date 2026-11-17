# Model Card: GLM Specialist (`GLMSpecialist`)

**Module:** `src/models/specialists/glm_specialist.py`  
**Provider:** Zhipu AI (ZAI)  
**Target Models (2):** `glm-5.3`, `glm-5.3-flash`  
**Artifacts:** `artifacts/models/glm_specialist/`  
**OOF Predictions:** `artifacts/oof/glm_specialist_oof.parquet`

---

## 1. Motivation & Problem Solved
Binary distinction between the flagship `glm-5.3` and lightweight `glm-5.3-flash`. Because there are only 2 models, binary logistic calibration with focal weighting produces high discriminability.

## 2. Features Used
- **129 Dense Stylometric Markers:**
  - Punctuation rhythm and commas per sentence
  - Syntactic depth and complex conjunctions
  - Root TTR and vocabulary dispersion
- **Centered TF-IDF Residuals**

## 3. Training & Validation
- Trained on 300 Zhipu samples across 5 folds.
- 5-Fold Prompt-Disjoint Balanced Accuracy: **54.00%** (Chance = 50.00%, Global model on this family = 48.00%).
- **+6.00% over global model.**
