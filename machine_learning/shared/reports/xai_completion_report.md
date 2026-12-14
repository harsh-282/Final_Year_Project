# Week 5 & Week 6 Completion Report — XAI Standardization & Integration Prep

**Project Title:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction

---

## 1. Completed Tasks
- **Week 5 — XAI Standardization:**
  - Inspected and reused existing SHAP & LIME outputs and summary plots across Diabetes, Heart Disease, and CKD without retraining or modifying any saved models.
  - Created standardized JSON schema (`shared/xai/explanation_schema.py`) supporting SHAP and LIME separately with `direction` (`positive`/`negative`), raw values, global importance, and research disclaimer.
  - Built reusable, cached inference helpers (`shared/xai/explanation_helpers.py`) enforcing exact 8-, 13-, and 24-feature schemas.
  - Verified all three SHAP summary plots (`random_forest_shap_summary.png`, `heart_shap_summary.png`, `ckd_shap_summary.png`) exist and are intact.
- **Week 6 — Integration Prep, Latency & Metrics:**
  - Exposed API-compatible `generate_explanation(disease, input_data, method="SHAP")` and `preload_disease()`.
  - Benchmarked CPU latency (`shared/xai/latency_benchmark.py` → `xai_latency_report.json`).
  - Defined MongoDB-ready history schema (`build_history_record()`).
  - Consolidated evaluation metrics across all 24 model runs (`consolidated_model_metrics.csv` & `consolidated_model_metrics.md`).

---

## 2. Top Global SHAP Features Across All Three Diseases
- **Diabetes (`Random Forest`, `TreeExplainer`):** `Glucose` (`0.13532`), `BMI` (`0.07532`), `Age` (`0.05506`), `DiabetesPedigreeFunction` (`0.04118`), `Insulin` (`0.03414`).
- **Heart Disease (`Logistic Regression C=0.1`, `LinearExplainer`):** `ca` (`0.73796`), `sex` (`0.46169`), `exang` (`0.30456`), `thalach` (`0.26753`), `cp_4.0` (`0.25855`), `thal_7.0` (`0.22792`), `oldpeak` (`0.21072`).
- **CKD (`Soft Voting Tuned`, `KernelExplainer`):** `hemo` (`0.10073`), `sg` (`0.08625`), `pcv` (`0.04482`), `al` (`0.04388`), `sc` (`0.03826`), `rc` (`0.02142`).

*(Note: Feature contributions explain model predictions and do not establish medical causation.)*

---

## 3. Measured CPU Latency (Warm Cached Models & Explainers)

| Disease | Model Load (Cold) | Prediction (Warm) | SHAP Total (Warm) | LIME Total (Warm) | Under 2s Target? |
|---|---:|---:|---:|---:|---|
| **Diabetes** | 57.9 ms | 22.1 ms | **29.0 ms** | **59.2 ms** | **Yes** |
| **Heart Disease** | 5.3 ms | 26.6 ms | **33.8 ms** | **68.1 ms** | **Yes** |
| **CKD** | 220.9 ms | 61.9 ms | **205.7 ms** | **217.2 ms** | **Yes** |

*Trade-off note:* For CKD's Soft Voting `KernelExplainer`, a 10-cluster `shap.kmeans` background and `nsamples=50` are used for live API speed (`205.7 ms`), whereas offline analysis in `ckd/explainability/explain.py` used `40` background samples and `nsamples=80`. For LIME, `num_samples=500` is used for live inference.

---

## 4. Remaining Responsibilities for Backend/Frontend Developer
1. Wire `generate_explanation()` into `backend/controllers/heart_controller.py`, `diabetes_controller.py`, and `ckd_controller.py` (calling `preload_disease()` at Flask startup).
2. Store `build_history_record()` documents in MongoDB Atlas (`predictions` collection) and expose them via `GET /api/history`.
3. Update `HeartDisease.jsx`, `CKD.jsx`, and `ResultCard.jsx` to send exact schemas and render `explanation.features` + `global_feature_importance`.
4. Note the **CKD audit warning** (`400`-row single cohort with high univariate separability) in final project documentation.
