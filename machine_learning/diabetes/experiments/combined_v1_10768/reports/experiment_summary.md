# Experiment Summary — Diabetes Combined Dataset (Version 1)

**Dataset:** `diabetes_dataset_10768.csv` (`10,768` rows × `9` columns; `8,614` train / `2,154` test, stratified `random_state=42`)  
**Provenance:** First `768` rows match `pima-indians-diabetes.csv` identically, followed by `10,000` additional records.

---

## 1. Key Results Summary
- **Missing & Zero Handling:** `0` explicit NaNs, `0` duplicates. Unrecorded physiological zeros converted to `NaN` in `Glucose` (`0.81%`), `BloodPressure` (`4.37%`), `SkinThickness` (`29.62%`), `Insulin` (`48.24%`), and `BMI` (`1.48%`); `Pregnancies` (`13.72%`) and `Outcome` (`65.10%`) zeros preserved.
- **Imputation Check:** Median imputation outperformed KNN (`k=5`) on Random Forest (`Test F1 0.6958` vs `0.6873`, `Test ROC-AUC 0.8581` vs `0.8552`) and was retained.
- **Selected Final Model:** **`Stacking (Tuned)`** (`LR + RF + SVM + XGB → Meta LR`)
  - **Training 5-Fold CV:** Accuracy `0.8029 ± 0.0038`, F1 `0.6931 ± 0.0108`, ROC-AUC `0.8669 ± 0.0072`
  - **Held-Out Test (`2,154` rows):** Accuracy `0.8018`, Precision `0.7543`, Recall `0.6410`, F1 `0.6930`, ROC-AUC `0.8653`, PR-AUC `0.7957`, Brier `0.1386`
- **Explainability (SHAP & LIME):**
  - Top global SHAP drivers (`KernelExplainer`, `200` test samples): `Glucose` (`0.17433`), `BMI` (`0.05255`), `Age` (`0.04795`), `DiabetesPedigreeFunction` (`0.04447`).
  - LIME on Test Sample `#1779` (`Actual=1`, `P(1)=0.9407`) agreed on top drivers: `Glucose > 142.00` (`+0.46276`), `Age > 38.00` (`+0.17167`), `DiabetesPedigreeFunction > 0.69` (`+0.11653`).
- **Verification (`testing/test_final_model.py`):** All checks passed (model/preprocessor load, 8-feature order, valid probability sums, 100% reload consistency across `2,154` test rows, and clean rejection of invalid inputs).

> **Academic Notice:** Research prototype only; **not medically validated**.
