# Heart Disease Combined Dataset Experiment — Version 1 (10,303 Records)

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Module:** `machine_learning/heart_disease/experiments/combined_v1_10303/`  
**Dataset:** `machine_learning/heart_disease/dataset/heart_disease_dataset_10303.csv` (`10,303 × 14`)

This experiment executes the complete 10-step ML + XAI workflow on the expanded 10,303-record Heart Disease dataset in strict isolation from:
- The original 303-record Cleveland experiment (`heart_model.joblib`)
- The Flask backend (`POST /api/heart/predict`), React frontend, and MongoDB integration
- Diabetes and CKD modules

## Folder Layout
- `experiment_config.json` & `dataset_info.json` — experiment & provenance configuration
- `preprocessing/` — `handle_missing_values.py`, `imputation_comparison.py`, `preprocess.py`
- `training/` — `train.py`, `ensemble.py`, `stacking_ensemble.py`, `hyperparameter_tuning.py`
- `evaluation/` — `evaluate.py`, `compare_models.py`, `cross_validation.py`, `plots/`
- `explainability/` — `explain.py`, `shap_results.json`, `lime_results.json`, `plots/`
- `saved_models/` — `individual/`, `ensembles/`, `heart_disease_final_model.joblib`, `heart_disease_preprocessor.joblib`, `heart_disease_model_metadata.json`
- `testing/` — `test_final_model.py`
- `reports/` — EDA, zero-analysis, missing-value, preprocessing, comparison, and audit reports

