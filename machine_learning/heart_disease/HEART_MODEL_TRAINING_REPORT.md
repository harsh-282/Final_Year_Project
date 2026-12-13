# Heart Disease — Individual Model Training Report (Step 6)

**Script:** `training/train.py`  
**Outputs:** `evaluation/heart_individual_comparison.csv`, `evaluation/heart_individual_results.json`, 6 baseline `.joblib` pipelines in `saved_models/`.

| Model | CV Acc | CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.8429** | **0.8223** | **0.9065** | 0.8689 | 0.8125 | 0.9286 | 0.8667 | **0.9578** | **0.9408** | **0.0854** |
| SVM | 0.8180 | 0.7908 | 0.8866 | **0.9180** | **0.8710** | **0.9643** | **0.9153** | 0.9567 | 0.9097 | 0.0876 |
| KNN | 0.8014 | 0.7798 | 0.8628 | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9475 | 0.9034 | 0.0944 |
| Random Forest | 0.8221 | 0.7963 | 0.8864 | 0.9016 | 0.8438 | **0.9643** | 0.9000 | 0.9443 | 0.9203 | 0.0998 |
| XGBoost | 0.7642 | 0.7444 | 0.8623 | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9221 | 0.9001 | 0.1128 |
| Decision Tree | 0.7067 | 0.6813 | 0.7048 | 0.7213 | 0.6774 | 0.7500 | 0.7119 | 0.7235 | 0.6228 | 0.2787 |
