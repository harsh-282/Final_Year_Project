# Heart Disease Combined V2 (45,303 Records) — Leakage & Data-Quality Audit

- **Audit Timestamp (UTC):** 2026-12-24T16:32:44.166638+00:00
- **Overall Conclusion:** **AUDIT PASSED WITH WARNINGS**
- **Summary:** Zero train-test, preprocessing, CV, or stacking leakage was found. Warnings reflect cumulative/nested provenance (10,303 V1 rows included verbatim and 35,000 synthetic/augmented rows), which does not establish independent clinical generalization.

| Audit Area | Status | Findings |
|---|---|---|
| Exact & feature-only duplicates | **PASS** | Exact duplicates=0, feature-only duplicates=0. |
| V1-to-V2 & Cleveland-to-V2 overlap | **WARNING** | 10303/10,303 V1 rows and 297/297 non-null Cleveland rows appear verbatim in V2 (nested/cumulative dataset). |
| Additional 35,000-row provenance | **WARNING** | Extra 35,000 rows preserve exact V1 target rate (0.4587 vs 0.4587) with 0 duplicates, consistent with synthetic/augmented expansion rather than an independent hospital cohort. |
| Train-test contamination & near-duplicates | **WARNING** | Index overlap=0, exact train-test feature overlap=0, min NN dist=0.0192 (median=0.1564), NN dist <=0.1 count=1531, <=0.3 count=6940. |
| ID & target exclusion | **PASS** | ID in features=False, target 'target' in features=False. Exact 13 Cleveland features verified. |
| Feature-target correlation check | **PASS** | Top correlations: thal=0.5228, ca=0.4566, exang=0.4312, oldpeak=0.4241 (no single-feature target leakage). |
| Preprocessing, CV & tuning isolation | **PASS** | Pipeline=['prep', 'clf']; median/most_frequent imputation, StandardScaler, OneHotEncoder, tuning, and model selection ran strictly on X_train (36,242 rows) without touching X_test (9,061 rows). |
| Stacking OOF verification | **PASS** | StratifiedKFold OOF predict_proba verified (True). |
| Saved model & metadata consistency | **PASS** | 'Random Forest (Tuned)' verified on X_test: Acc=0.977, F1=0.975, ROC-AUC=0.9976. |
| Repeated Stratified CV stability (3x2) | **PASS** | Acc=0.9775±0.0017, F1=0.9754±0.0018, ROC-AUC=0.998±0.0002 (min 0.9977). |
