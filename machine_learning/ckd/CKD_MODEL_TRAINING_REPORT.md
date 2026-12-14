# CKD — Individual Model Training Report (Step 6)

**Script:** `training/train.py`  
**Outputs:** `evaluation/ckd_individual_comparison.csv`, `evaluation/ckd_individual_results.json`, 6 baseline `.joblib` pipelines.

| Model | CV Acc | CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | 0.9938 | 0.9950 | **1.0000** | 0.9875 | 1.0000 | 0.98 | 0.9899 | **1.0000** | **1.0000** | 0.0105 |
| **SVM** | **0.9969** | **0.9975** | **1.0000** | 0.9750 | 1.0000 | 0.96 | 0.9796 | **1.0000** | **1.0000** | 0.0069 |
| **Random Forest** | 0.9906 | 0.9927 | 0.9994 | **1.0000** | 1.0000 | **1.00** | **1.0000** | **1.0000** | **1.0000** | 0.0080 |
| **XGBoost** | 0.9812 | 0.9851 | 0.9983 | 0.9875 | 1.0000 | 0.98 | 0.9899 | **1.0000** | **1.0000** | **0.0052** |
| **KNN** | 0.9594 | 0.9663 | 0.9940 | 0.9625 | 1.0000 | 0.94 | 0.9691 | 0.9900 | 0.9925 | 0.0250 |
| **Decision Tree** | 0.9594 | 0.9671 | 0.9592 | 0.9750 | 1.0000 | 0.96 | 0.9796 | 0.9800 | 0.9850 | 0.0250 |
