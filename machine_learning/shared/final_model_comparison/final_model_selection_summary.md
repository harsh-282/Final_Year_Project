# Final Model Selection Summary (Diabetes, Heart Disease & CKD)

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Scope:** Independent comparison of **Original**, **Combined V1 (~10k)**, and **Combined V2 (~45k)** experiments per disease.  
**Status:** Analysis & Recommendation Only — No models have been swapped into Flask.

---

## Consolidated Final Selection Table

| Disease | Original Selected Model | V1 Selected Model | V2 Selected Model | Recommended Final Model | Selected Dataset Version |
|---|---|---|---|---|---|
| **Diabetes** | **Random Forest** (`768` rows) | **Stacking (Tuned)** (`10,768` rows) | **Stacking (Tuned)** (`45,768` rows) | **Random Forest** *(provisional primary)* / **Stacking (Tuned)** *(V1 expanded)* | **Original PIMA (`768`)** *(primary)* / **Combined V1 (`10,768`)** *(experimental)* |
| **Heart Disease** | **Logistic Regression (`C=0.1`)** (`303` rows) | **Soft Voting (Tuned)** (`10,303` rows) | **Random Forest (Tuned)** (`45,303` rows) | **Logistic Regression (`C=0.1`)** *(provisional primary)* / **Soft Voting (Tuned)** *(V1 expanded)* | **Original Cleveland (`303`)** *(primary)* / **Combined V1 (`10,303`)** *(experimental)* |
| **CKD** | **Soft Voting (Tuned)** (`400` rows) | **Random Forest (Tuned)** (`10,400` rows) | **Random Forest (Tuned)** (`45,400` rows) | **Soft Voting (Tuned)** *(provisional primary)* | **Original UCI CKD (`400`)** *(primary)* |

---

## Justification by Disease

### 1. Diabetes (`final_diabetes_model_comparison.md`)
- **Why Recommended:** **Original `Random Forest` (`diabetes_final_model.joblib`)** is grounded purely in real UCI PIMA patient records (`768` rows; Test F1 `0.6535`, Test AUC `0.8181`, Brier `0.1632`) and is already verified end-to-end with Flask (`46/46 PASS`). **Combined V1 `Stacking (Tuned)`** (`CV AUC 0.8669`, `Test F1 0.6930`, `Test AUC 0.8653`, `Brier 0.1386`) is the strongest expanded experimental model.
- **Why V2 (`45,768`) Was Not Selected:** V2 embeds all `10,768` V1 rows and `768` PIMA rows verbatim, adds `35,000` synthetic/augmented rows, and introduces `168` train-test near-duplicates (`dist <= 0.1`), inflating tree/KNN AUC to `0.9889` without independent clinical evidence.
- **Additional Validation Required:** Evaluation on an independent, non-overlapping external clinical diabetes cohort + threshold calibration for higher Recall.

### 2. Heart Disease (`final_heart_disease_model_comparison.md`)
- **Why Recommended:** **Original Cleveland `Logistic Regression` (`heart_model.joblib`)** achieves strong real-cohort discrimination (`Test AUC 0.9610`, `Test Recall 0.9286`, `Test F1 0.8667`, `Brier 0.0873`) with fast `LinearExplainer` SHAP interpretability and zero synthetic inflation. **Combined V1 `Soft Voting (Tuned)`** (`CV AUC 0.9686`, `Test AUC 0.9721`, `Brier 0.0635`) is the best expanded ensemble.
- **Why V2 (`45,303`) Was Not Selected:** V2 contains `1,531` test rows within Euclidean distance `<= 0.1` of `X_train` (`35,000` synthetic/augmented rows), inflating Random Forest CV AUC to `0.9980` while Logistic Regression dropped to `0.9412`—indicating synthetic manifold memorization.
- **Additional Validation Required:** External validation on independent multi-center cardiology records.

### 3. Chronic Kidney Disease (`final_ckd_model_comparison.md`)
- **Why Recommended:** **Original UCI CKD `Soft Voting (Tuned)` (`ckd_model.joblib`)** already achieves `1.0000` CV/Test ROC-AUC (`Brier 0.0065`) on real UCI records and is verified in the live Flask backend.
- **Why V1 (`10,400`) / V2 (`45,400`) Were Not Promoted:** Both embed all `400` original rows verbatim and add `10,000`–`35,000` synthetic/augmented records (`460` V2 test rows with NN `dist <= 0.1`), offering no independent clinical evidence beyond the original `400`-record cohort.
- **Additional Validation Required:** Prospective external renal cohort testing with noisy/borderline real-world lab values.

---

## Disclaimer
All models across Original, Combined V1, and Combined V2 are **academic research prototypes** for clinical decision-support demonstration only and are **not medically validated** for diagnostic use.
