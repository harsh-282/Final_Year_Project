# Consolidated Model Evaluation Metrics (All Three Diseases)

**Source CSV:** `machine_learning/shared/reports/consolidated_model_metrics.csv`  
**Note:** Training 5-Fold Stratified CV metrics and held-out test metrics are kept strictly separated. Missing `Test PR-AUC` / `Test Brier` cells for non-selected Diabetes baseline models indicate metrics not computed in Step 6 (`N/A` — never invented).

---

## 1. Selected Final Models & Justification

| Disease | Selected Final Model | Model Artifact | Key Justification |
|---|---|---|---|
| **Diabetes** | **Random Forest** | `diabetes/saved_models/diabetes_final_model.joblib` | Highest held-out test F1 (`0.6535`), Recall (`0.6111`), PR-AUC (`0.6989`), and lowest Brier score (`0.1632`) compared to Soft Voting (`0.6465` F1) and Stacking (`0.5455` F1). |
| **Heart Disease** | **Logistic Regression (`C=0.1`)** | `heart_disease/saved_models/heart_model.joblib` | Highest **Training CV ROC-AUC (`0.9099`)** without test-set leakage, plus strong test generalization (`0.9610` ROC-AUC, `0.9286` Recall, `0.0873` Brier). |
| **CKD** | **Soft Voting Ensemble (Tuned)** | `ckd/saved_models/ckd_model.joblib` | Highest combined **Training CV ROC-AUC (`1.0000`)**, **CV F1 (`0.9975`)**, and **CV Accuracy (`0.9969`)**, with `1.0000` test F1/ROC-AUC and `0.0065` Brier. |

> **CKD Audit Warning:** An independent 50-fold `RepeatedStratifiedKFold` audit on CKD (`320` train rows) confirmed zero data leakage (`Acc = 0.9944 ± 0.0107`, `F1 = 0.9956 ± 0.0084`, `ROC-AUC = 1.0000 ± 0.0002`), **but flagged a reliability warning**: the UCI CKD dataset is a small `400`-row single cohort with high univariate separability (`hemo` AUC `0.9688`, `pcv` `0.9524`, `sc` `0.9227`, `sg` `0.9213`). External hospital validation is required before clinical claims.

---

## 2. Diabetes (`pima-indians-diabetes.csv` — 614 Train / 154 Test)

| Model | Stage | CV Acc | CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest (Final)** | Baseline | 0.7639 | 0.6330 | 0.8154 | **0.7727** | 0.7021 | **0.6111** | **0.6535** | 0.8181 | **0.6989** | **0.1632** |
| Soft Voting Ensemble | Ensemble | 0.7752 | 0.6463 | 0.8292 | **0.7727** | **0.7111** | 0.5926 | 0.6465 | **0.8220** | 0.6820 | 0.1663 |
| Stacking Ensemble | Ensemble | **0.7833** | **0.6535** | **0.8404** | 0.7078 | 0.6000 | 0.5000 | 0.5455 | 0.8148 | 0.6891 | 0.1742 |
| XGBoost | Baseline | 0.7378 | 0.6117 | 0.7823 | 0.7662 | 0.6957 | 0.5926 | 0.6400 | 0.8057 | N/A | N/A |
| KNN | Baseline | 0.7296 | 0.5939 | 0.7843 | 0.7532 | 0.6600 | 0.6111 | 0.6346 | 0.7899 | N/A | N/A |
| SVM | Baseline | 0.7801 | 0.6485 | 0.8333 | 0.7403 | 0.6522 | 0.5556 | 0.6000 | 0.7964 | N/A | N/A |
| Logistic Regression | Baseline | 0.7882 | 0.6545 | 0.8434 | 0.7078 | 0.6000 | 0.5000 | 0.5455 | 0.8130 | N/A | N/A |
| Decision Tree | Baseline | 0.6726 | 0.5518 | 0.6510 | 0.6818 | 0.5532 | 0.4815 | 0.5149 | 0.6357 | N/A | N/A |

---

## 3. Heart Disease (`heart_disease_cleveland.csv` — 242 Train / 61 Test, Tuned)

| Model | Stage | CV Acc | CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Final)** | Tuned | 0.8428 | 0.8220 | **0.9099** | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9610 | 0.9446 | 0.0873 |
| Soft Voting (Tuned) | Tuned Ensemble | 0.8305 | 0.8022 | 0.9068 | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.9610 | 0.9523 | 0.0924 |
| Stacking (Tuned) | Tuned Ensemble | 0.8346 | 0.8111 | 0.9061 | 0.8852 | 0.8387 | 0.9286 | 0.8814 | **0.9665** | **0.9597** | 0.0840 |
| SVM | Tuned | **0.8469** | **0.8229** | 0.9043 | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9567 | 0.9361 | 0.0898 |
| Random Forest | Tuned | 0.8305 | 0.8022 | 0.9023 | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.9513 | 0.9405 | 0.1059 |
| KNN | Tuned | 0.8223 | 0.7961 | 0.8887 | **0.9016** | **0.8667** | 0.9286 | **0.8966** | **0.9665** | 0.9407 | **0.0811** |
| XGBoost | Tuned | 0.8304 | 0.8091 | 0.8864 | 0.8852 | 0.8621 | 0.8929 | 0.8772 | 0.9491 | 0.9482 | 0.1039 |
| Decision Tree | Tuned | 0.7728 | 0.7428 | 0.8319 | 0.8689 | 0.8571 | 0.8571 | 0.8571 | 0.8712 | 0.8086 | 0.1328 |

---

## 4. Chronic Kidney Disease (`kidney_disease.csv` — 320 Train / 80 Test, Tuned)

| Model | Stage | CV Acc | CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Soft Voting (Final)** | Tuned Ensemble | **0.9969** | **0.9975** | **1.0000** | **1.0000** | **1.0000** | **1.00** | **1.0000** | **1.0000** | **1.0000** | 0.0065 |
| Stacking (Tuned) | Tuned Ensemble | 0.9938 | 0.9951 | **1.0000** | **1.0000** | **1.0000** | **1.00** | **1.0000** | **1.0000** | **1.0000** | **0.0018** |
| Logistic Regression | Tuned | 0.9938 | 0.9950 | **1.0000** | 0.9875 | **1.0000** | 0.98 | 0.9899 | **1.0000** | **1.0000** | 0.0119 |
| SVM | Tuned | 0.9906 | 0.9924 | **1.0000** | 0.9750 | **1.0000** | 0.96 | 0.9796 | **1.0000** | **1.0000** | 0.0047 |
| Random Forest | Tuned | 0.9938 | 0.9951 | 0.9996 | 0.9875 | 0.9804 | **1.00** | 0.9901 | **1.0000** | **1.0000** | 0.0141 |
| KNN | Tuned | 0.9625 | 0.9690 | 0.9994 | 0.9625 | **1.0000** | 0.94 | 0.9691 | **1.0000** | **1.0000** | 0.0243 |
| XGBoost | Tuned | 0.9781 | 0.9826 | 0.9990 | **1.0000** | **1.0000** | **1.00** | **1.0000** | **1.0000** | **1.0000** | 0.0041 |
| Decision Tree | Tuned | 0.9719 | 0.9780 | 0.9821 | 0.9750 | 0.9800 | 0.98 | 0.9800 | 0.9893 | 0.9921 | 0.0202 |
