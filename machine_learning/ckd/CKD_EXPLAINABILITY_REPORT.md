# CKD — SHAP & LIME Explainability Report (Step 9)

**Model Explained:** `Soft Voting (Tuned)` (`saved_models/ckd_selected_tuned_pipeline.joblib`)  
**Script:** `explainability/explain.py`  
**Outputs:** `ckd_shap_summary.png`, `ckd_shap_bar.png`, `ckd_shap_local.png`, `ckd_lime_explanation.html`, `ckd_explainability_results.json`.

> **Disclaimer:** SHAP and LIME values explain how features influenced model predictions; they do not establish medical causation.

## 1. Top 10 Global Features (Mean `|SHAP|` via `KernelExplainer`)
1. `hemo` (`0.10073`)
2. `sg` (`0.08625`)
3. `pcv` (`0.04482`)
4. `al` (`0.04388`)
5. `sc` (`0.03826`)
6. `rc` (`0.02142`)
7. `htn_no` (`0.01669`)
8. `bgr` (`0.01519`)
9. `su` (`0.01110`)
10. `dm_no` (`0.01077`)

## 2. Local Explanation Consistency (Test Sample #48, Actual = `1`, `P(CKD) = 0.9987`)
- LIME rules align closely with SHAP: `sg <= 1.01` (`+0.15155`), `hemo <= 10.90` (`+0.10790`), `al > 2.00` (`+0.08546`), `htn=yes` (`+0.07009`), `pcv <= 34.00` (`+0.05005`), `dm=yes` (`+0.04893`), and `1.20 < sc <= 2.80` (`+0.03917`).
