# Model Card: Global Base Models (Ridge & Logistic Regression)

**Path:** `src/models/baselines.py`  
**Artifacts:** `artifacts/models/base_ridge.joblib`, `artifacts/models/base_logistic.joblib`

---

## 1. Role in Ensemble
Estimates the global prior distribution across all 18 frontier models. It provides the strong foundation for global lab attribution (~67-70% lab accuracy).

## 2. Feature Representation
- **Word N-Grams:** 1-3 grams, sublinear TF scaling, max features = 25,000.
- **Char N-Grams:** 3-5 grams, case-sensitive (captures capitalization habits, function naming, camelCase), max features = 40,000.
- **Prompt Mean Centering:** Centered residuals $\mathbf{x} - \bar{\mathbf{x}}_{\text{prompt}}$ via `PromptCenteringTransformer`.

## 3. Estimator Architectures
1. **Calibrated Ridge Classifier:**
   - Multi-class linear ridge regression with L2 regularization ($\alpha = 1.0$).
   - Wrapped in `CalibratedClassifierCV(method='sigmoid', cv=3)` to output well-calibrated posterior probabilities.
2. **Multinomial Logistic Regression:**
   - Regularized cross-entropy minimization with `C=1.0`, `solver='saga'`, `class_weight='balanced'`.

## 4. Empirical Performance (5-Fold Prompt-Disjoint CV)
| Estimator | Balanced Accuracy | Lab Accuracy | Realistic $k \approx 2$ BA |
| :--- | :---: | :---: | :---: |
| Calibrated Ridge | 0.3104 | 66.10% | 0.3090 |
| Logistic Regression | 0.3289 | 67.25% | 0.3275 |
| **Blended (0.29 Ridge + 0.71 Logistic)** | **0.3211** | **68.40%** | **0.3208** |
