# CKD Combined V1 (10,400 Records) — Dataset Quality & Leakage Audit Report

- **Audit Timestamp (UTC):** 2026-12-23T08:00:21.991430+00:00
- **Overall Conclusion:** **AUDIT PASSED WITH WARNINGS**
- **Summary:** Zero train-test, preprocessing, CV, or stacking leakage was found. Warnings reflect dataset provenance (all 400 original records embedded verbatim, 10,000 synthetic/augmented rows, and strong feature-target separability yielding ROC-AUC = 1.0000), which does not establish independent clinical generalization.

## Audit Matrix

| Audit Area | Status | Findings |
|---|---|---|
| Original 400-record inclusion | **WARNING** | 400/400 original UCI CKD records match verbatim inside kidney_disease_dataset_10400.csv (nested/overlapping dataset). |
| Provenance of extra 10,000 records | **WARNING** | Extra 10,000 records preserve exact original class ratio (0.6250 vs 0.6250) and missingness rate (0.1057 vs 0.1054) with 0 duplicates, consistent with synthetic/augmented expansion rather than an independent external hospital cohort. |
| Duplicate rows & feature duplicates | **PASS** | Exact duplicates = 0; feature-only duplicates = 0. |
| Train-test overlap & near-duplicates | **PASS** | Index overlap = 0; exact train-test feature overlap = 0; min Euclidean NN distance = 0.4288 (median = 2.2185); NN dist <= 0.1 count = 0, <= 0.5 count = 1. |
| ID & target exclusion | **PASS** | 'id' in features = False; 'classification' in features = False. Exact 24 clinical predictors verified. |
| Feature-target separation & ROC-AUC = 1.0000 | **WARNING** | Strong clinical separation (hemo corr=-0.7827, pcv corr=-0.7634, al corr=0.6116, sg corr=-0.7588) plus synthetic/augmented distribution alignment explains why LR/RF/SVM/XGBoost/Ensembles reach ROC-AUC = 1.0000. |
| Pipeline leakage & CV isolation | **PASS** | Preprocessor ('prep') is bundled inside Pipeline with 'clf' (['prep', 'clf']); imputation, scaling, OHE, tuning, and model selection ran strictly on X_train (8,320 rows) without touching X_test (2,080 rows). |
| Stacking implementation & artifacts | **PASS** | stacking.joblib=True, stacking_tuned.joblib=True, stacking_results.json=True; StratifiedKFold OOF predict_proba verified (True); Test F1=0.9988. |
| Final model & metadata verification | **PASS** | Selected 'Random Forest (Tuned)' verified on X_test: Acc=0.9981, F1=0.9985, ROC-AUC=1.0 (exact match to metadata). |
| Repeated Stratified CV (5x3 on X_train) | **PASS** | Acc=0.99948±0.00062 (min 0.9982), F1=0.99958±0.00049 (min 0.99856), ROC-AUC=1.0±0.0 (min 1.0). |

## Top Numerical Feature Correlations with Target (`classification`)

| Feature | Pearson r |
|---|---:|
| hemo | -0.7827 |
| pcv | -0.7634 |
| sg | -0.7588 |
| rc | -0.7201 |
| al | 0.6116 |
| sc | 0.4383 |
| bgr | 0.4316 |
| su | 0.4166 |

## Repeated Stratified CV (5 Splits × 3 Repeats = 15 Folds on `X_train`)

- **Accuracy:** `0.99948` ± `0.00062` (min `0.9982`)
- **F1-Score:** `0.99958` ± `0.00049` (min `0.99856`)
- **ROC-AUC:** `1.0` ± `0.0` (min `1.0`)
