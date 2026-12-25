# Diabetes Combined V2 (45,768 Records) — Leakage & Data-Quality Audit

- **Audit Timestamp (UTC):** 2026-12-24T09:28:58.262283+00:00
- **Overall Conclusion:** **AUDIT PASSED WITH WARNINGS**
- **Summary:** No train-test, preprocessing, CV, or stacking leakage was found. Warnings reflect cumulative/nested provenance (10,768 V1 rows included verbatim and 35,000 synthetic/augmented rows), which does not establish independent clinical generalization.

| Audit Area | Status | Findings |
|---|---|---|
| Exact & feature-only duplicates | **PASS** | Exact duplicates=0, feature-only duplicates=0. |
| V1-to-V2 & PIMA-to-V2 overlap | **WARNING** | 10768/10,768 V1 rows and 768/768 PIMA rows appear verbatim in V2 (nested/cumulative dataset). |
| Additional 35,000-row provenance | **WARNING** | Extra 35,000 rows preserve exact V1 Outcome rate (0.3490 vs 0.3490) with 0 duplicates, consistent with synthetic/augmented expansion rather than an independent external cohort. |
| Train-test contamination & near-duplicates | **WARNING** | Index overlap=0, exact train-test feature overlap=0, min NN dist=0.0031 (median=0.3002), NN dist <=0.1 count=168, <=0.3 count=4574. |
| ID & target exclusion | **PASS** | ID in features=False, target 'Outcome' in features=False. Exact 8 PIMA features verified. |
| Feature-target correlation check | **PASS** | Top correlations: Glucose=0.4652, BMI=0.279, Age=0.2549 (no single-feature target leakage). |
| Preprocessing, CV & tuning isolation | **PASS** | Pipeline=['prep', 'clf']; median imputation, scaling, tuning, and model selection ran strictly on X_train (36,614 rows) without touching X_test (9,154 rows). |
| Stacking OOF verification | **PASS** | StratifiedKFold OOF predict_proba verified (True). |
| Saved model & metadata consistency | **PASS** | 'Stacking (Tuned)' verified on X_test: Acc=0.9481, F1=0.9253, ROC-AUC=0.9889. |
| Repeated Stratified CV stability (3x2) | **PASS** | Acc=0.9422±0.0015, F1=0.9163±0.0026, ROC-AUC=0.986±0.0004 (min 0.9854). |
