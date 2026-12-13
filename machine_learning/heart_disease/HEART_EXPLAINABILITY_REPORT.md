# Heart Disease — SHAP & LIME Explainability Report (Step 9)

**Model Explained:** Tuned `Logistic Regression (C=0.1)` (`saved_models/heart_selected_tuned_pipeline.joblib`)  
**Script:** `explainability/explain.py`  
**Outputs:** `heart_shap_summary.png`, `heart_shap_bar.png`, `heart_shap_local.png`, `heart_lime_explanation.html`, `heart_explainability_results.json`.

> **Disclaimer:** SHAP and LIME explain model output contributions only and do not establish medical causation.

## 1. Top 10 Global Features (Mean `|SHAP|`, Encoded Feature Space)
1. `ca`: `0.73796`
2. `sex`: `0.46169`
3. `exang`: `0.30456`
4. `thalach`: `0.26753`
5. `cp_4.0`: `0.25855`
6. `thal_7.0`: `0.22792`
7. `thal_3.0`: `0.22106`
8. `oldpeak`: `0.21072`
9. `slope_2.0`: `0.15304`
10. `slope_1.0`: `0.13157`

## 2. Local Explanation Consistency (Test Sample #41, Actual = `1`, `P(1) = 0.9870`)
- Top LIME rules strongly align with SHAP global importance: `ca > 1.00` (`+0.32857`), `0.00 < sex <= 1.00` (`+0.20322`), `0.00 < exang <= 1.00` (`+0.13792`), `thalach <= 134.50` (`+0.13676`), and `oldpeak > 1.60` (`+0.09349`).
