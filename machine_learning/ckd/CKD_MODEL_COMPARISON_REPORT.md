# CKD — Tuned 8-Model Comparison Report (Step 8)

**Script:** `evaluation/tune_and_evaluate.py`  
**Tuning Metric:** Training 5-Fold Stratified CV `roc_auc` (zero test-set leakage)  
**Outputs:** `ckd_final_comparison.csv`, `ckd_final_evaluation.json`, `ckd_roc_curves.png`, `ckd_pr_curves.png`, `ckd_model_comparison_chart.png`, `ckd_confusion_matrices.png`.

| Model (Tuned) | CV Acc | CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Soft Voting (Tuned)** | **0.9969** | **0.9975** | **1.0000** | **1.0000** | **1.0000** | **1.00** | **1.0000** | **1.0000** | **1.0000** | 0.0065 |
| **Stacking (Tuned)** | 0.9938 | 0.9951 | **1.0000** | **1.0000** | **1.0000** | **1.00** | **1.0000** | **1.0000** | **1.0000** | **0.0018** |
| **Logistic Regression (`C=0.5`)** | 0.9938 | 0.9950 | **1.0000** | 0.9875 | **1.0000** | 0.98 | 0.9899 | **1.0000** | **1.0000** | 0.0119 |
| **SVM (`C=0.1, rbf`)** | 0.9906 | 0.9924 | **1.0000** | 0.9750 | **1.0000** | 0.96 | 0.9796 | **1.0000** | **1.0000** | 0.0047 |
| **Random Forest (`d=4, n=200`)** | 0.9938 | 0.9951 | 0.9996 | 0.9875 | 0.9804 | **1.00** | 0.9901 | **1.0000** | **1.0000** | 0.0141 |
| **KNN (`k=7, distance`)** | 0.9625 | 0.9690 | 0.9994 | 0.9625 | **1.0000** | 0.94 | 0.9691 | **1.0000** | **1.0000** | 0.0243 |
| **XGBoost (`lr=0.05, d=2, n=100`)** | 0.9781 | 0.9826 | 0.9990 | **1.0000** | **1.0000** | **1.00** | **1.0000** | **1.0000** | **1.0000** | 0.0041 |
| **Decision Tree (`d=4, split=5`)** | 0.9719 | 0.9780 | 0.9821 | 0.9750 | 0.9800 | 0.98 | 0.9800 | 0.9893 | 0.9921 | 0.0202 |

- **Selected Best Model:** **Soft Voting (Tuned)** — achieved the highest combined **Training CV ROC-AUC (`1.0000`)**, **CV F1 (`0.9975`)**, and **CV Accuracy (`0.9969`)** without test-set leakage, plus `1.0000` Test F1/ROC-AUC and `0.0065` Brier score.
