# Week 4 Completion Report — CKD ML Module

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction

## Completed Steps (2–10)
- **Step 2:** `zero_analysis.py` → `evaluation/ckd_zero_analysis_report.json` (`al=199` and `su=290` zeros preserved as valid ordinal absence).
- **Steps 3–5:** `preprocessing/handle_missing_values.py`, `preprocessing/preprocess.py` → cleaned `ckd\t`, tabs/spaces, `?` tokens, and `pcv/wc/rc`; built 24-feature `ColumnTransformer` (`34` encoded features) and 80/20 stratified split (`320/80`); saved `ckd_preprocessor.joblib` & `ckd_preprocessing_config.json`.
- **Step 6:** `training/train.py` → 6 baseline models trained & evaluated (`ckd_individual_comparison.csv`).
- **Step 7:** `training/ensemble.py` → Soft Voting & Stacking ensembles trained & evaluated (`ckd_ensemble_results.json`).
- **Step 8:** `evaluation/tune_and_evaluate.py` → `GridSearchCV` tuning (`roc_auc` on train CV only) across all 6 models + tuned Soft Voting & Stacking; generated comparison CSV/JSON and 4 plots.
- **Step 9:** `explainability/explain.py` → SHAP (`KernelExplainer`) + LIME explanations (`ckd_shap_*.png`, `ckd_lime_explanation.html`, `ckd_explainability_results.json`).
- **Step 10:** `training/save_final_model.py`, `testing/test_final_model.py` → exported & verified `saved_models/ckd_model.joblib` + `ckd_model_metadata.json`.

## Final Selected Model
- **`Soft Voting (Tuned)`** (`machine_learning/ckd/saved_models/ckd_model.joblib`)
- Training 5-Fold CV: **Acc `0.9969`**, **F1 `0.9975`**, **ROC-AUC `1.0000`**
- Held-Out Test (`80` rows): **Acc `1.0000`**, **F1 `1.0000`**, **ROC-AUC `1.0000`**, **PR-AUC `1.0000`**, **Brier `0.0065`**

## Limitations & Next Step
- UCI CKD (`400` rows) is small and highly separable, which explains `0.99–1.00` scores across multiple classifiers; real-world external clinical cohorts may show lower generalization.
- Next: Hand over `heart_model.joblib` and `ckd_model.joblib` (+ metadata) for Flask API & React UI integration.
