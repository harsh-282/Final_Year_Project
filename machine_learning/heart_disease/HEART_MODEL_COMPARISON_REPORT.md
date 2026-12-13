# Heart Disease — Tuned 8-Model Comparison Report (Step 8)

**Script:** `evaluation/tune_and_evaluate.py`  
**Tuning Metric:** Training 5-Fold Stratified CV `roc_auc` (zero test-set leakage)  
**Outputs:** `heart_final_comparison.csv`, `heart_final_evaluation.json`, `heart_roc_curves.png`, `heart_pr_curves.png`, `heart_model_comparison_chart.png`, `heart_confusion_matrices.png`.

| Model (Tuned) | CV Acc | CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (`C=0.1`)** | 0.8428 | 0.8220 | **0.9099** | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9610 | 0.9446 | 0.0873 |
| Soft Voting (Tuned) | 0.8305 | 0.8022 | 0.9068 | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.9610 | 0.9523 | 0.0924 |
| Stacking (Tuned) | 0.8346 | 0.8111 | 0.9061 | 0.8852 | 0.8387 | 0.9286 | 0.8814 | **0.9665** | **0.9597** | 0.0840 |
| SVM (`C=0.5, linear`) | **0.8469** | **0.8229** | 0.9043 | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9567 | 0.9361 | 0.0898 |
| Random Forest (`depth=4, n=200`) | 0.8305 | 0.8022 | 0.9023 | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.9513 | 0.9405 | 0.1059 |
| KNN (`k=15, distance`) | 0.8223 | 0.7961 | 0.8887 | **0.9016** | **0.8667** | 0.9286 | **0.8966** | **0.9665** | 0.9407 | **0.0811** |
| XGBoost (`lr=0.05, d=2, n=50`) | 0.8304 | 0.8091 | 0.8864 | 0.8852 | 0.8621 | 0.8929 | 0.8772 | 0.9491 | 0.9482 | 0.1039 |
| Decision Tree (`depth=3`) | 0.7728 | 0.7428 | 0.8319 | 0.8689 | 0.8571 | 0.8571 | 0.8571 | 0.8712 | 0.8086 | 0.1328 |

- **Selection Rule (No Test Leakage):** Selected **Logistic Regression (`C=0.1`)** strictly by highest **Training 5-Fold CV ROC-AUC (`0.9099`)**. Tuned Soft Voting and Stacking ensembles are retained as evaluated alternatives (`heart_soft_voting_tuned.joblib`, `heart_stacking_tuned.joblib`).
