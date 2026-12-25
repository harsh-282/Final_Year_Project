# CKD Combined V2 (45,400 Records) — Leakage & Data-Quality Audit

- **Audit Timestamp (UTC):** 2026-12-24T17:56:40.465123+00:00
- **Overall Conclusion:** **AUDIT PASSED WITH WARNINGS**
- **Summary:** Zero train-test, preprocessing, CV, or stacking leakage was found. Warnings reflect cumulative/nested provenance (10,400 V1 rows included verbatim, 35,000 synthetic/augmented rows, and strong feature-target separation yielding ROC-AUC=1.0000), which does not establish independent clinical generalisation.

| Audit Area | Status | Findings |
|---|---|---|
| Exact & feature-only duplicates | **PASS** | Exact duplicates=0, feature-only duplicates=0. |
| V1-to-V2 & Original-to-V2 overlap | **WARNING** | 10400/10,400 V1 rows and 400/400 original UCI CKD rows appear verbatim in V2 (nested/cumulative dataset). |
| Additional 35,000-row provenance | **WARNING** | Extra 35,000 rows preserve exact V1 CKD rate (0.6250 vs 0.6250) and missingness (0.1029 vs 0.1057) with 0 duplicates, consistent with synthetic/augmented expansion. |
| Train-test contamination & near-duplicates | **WARNING** | Index overlap=0, exact train-test feature overlap=0, min NN dist=0.0016 (median=0.2385), NN dist <=0.1 count=460, <=0.5 count=7120. |
| ID & target exclusion | **PASS** | ID in features=False, target 'classification' in features=False. Exact 24 CKD predictors verified. |
| Feature-target separation & ROC-AUC = 1.0000 | **WARNING** | Strong clinical separation (hemo=-0.7728, pcv=-0.7481, sg=-0.7376, rc=-0.7048, al=0.6249) plus synthetic/augmented alignment explains ROC-AUC=1.0000. |
| Preprocessing, CV & tuning isolation | **PASS** | Pipeline=['prep', 'clf']; median/most_frequent imputation, StandardScaler, OneHotEncoder, tuning, and model selection ran strictly on X_train (36,320 rows) without touching X_test (9,080 rows). |
| Stacking OOF verification | **PASS** | StratifiedKFold OOF predict_proba verified (True). |
| Saved model & metadata consistency | **PASS** | 'Random Forest (Tuned)' verified on X_test: Acc=0.9998, F1=0.9998, ROC-AUC=1.0. |
| Repeated Stratified CV stability (3x2) | **PASS** | Acc=0.99975±0.00021, F1=0.9998±0.00017, ROC-AUC=1.0±0.0 (min 0.99999). |
