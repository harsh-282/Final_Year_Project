# Final Diabetes Model Audit

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Module:** Diabetes (`machine_learning/diabetes/`)

---

## 1. Candidate Models Audited
1. **Random Forest** (`saved_models/random_forest_pipeline.joblib`)
2. **Soft Voting Ensemble** (`saved_models/diabetes_soft_voting_ensemble.joblib`)
3. **Stacking Ensemble** (`saved_models/diabetes_stacking_ensemble.joblib`)

---

## 2. Final Decision: Retain **Random Forest** (`diabetes_final_model.joblib`)
- **Action:** Existing `saved_models/diabetes_final_model.joblib` and `saved_models/diabetes_model_metadata.json` were **kept unchanged** (not overwritten).
- **Justification (not accuracy alone):**
  - **Highest Held-Out Test F1-Score:** `0.6535` (vs. `0.6465` Soft Voting, `0.5455` Stacking).
  - **Highest Positive-Class Recall:** `0.6111` (`33/54` diabetic cases detected, vs. `32/54` Soft Voting, `27/54` Stacking) — critical for screening tasks where false negatives carry higher risk.
  - **Highest PR-AUC:** `0.6989` (vs. `0.6820` Soft Voting, `0.6891` Stacking).
  - **Best Probability Calibration (Brier Score):** `0.1632` (vs. `0.1663` Soft Voting, `0.1742` Stacking).
  - **Median vs. KNN Check:** Median imputation outperformed KNN (`k=5`, distance) across all held-out test metrics, confirming the existing median-imputation pipeline.
- **Alternative Models Retained:**
  - `diabetes_soft_voting_ensemble.joblib` remains available (strongest Test ROC-AUC `0.8220` and Precision `0.7111`).
  - `diabetes_stacking_ensemble.joblib` remains available (strongest training 5-fold CV F1 `0.6535` and CV ROC-AUC `0.8404`).

---

## 3. Verification & Schema Integrity
- **Exact 8 Features in Order:** `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`.
- **Target:** `Outcome` (`0 = No Diabetes`, `1 = Diabetes`).
- **Verification Suite:** `testing/test_final_model.py` passed all checks (Joblib load, feature order, valid probability sums `1.0000`, 100% reload consistency across synthetic + `154` held-out test rows, and clean rejection of missing/non-numeric/wrong-count inputs).
- **Disclaimer:** Academic research prototype only; **not medically validated** for clinical diagnosis.
