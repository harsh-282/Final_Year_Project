# CKD — Ensemble Learning Report (Step 7)

**Script:** `training/ensemble.py`  
**Base Estimators:** Logistic Regression, Random Forest, SVM (`probability=True`), XGBoost  
**Meta-Learner (Stacking):** Logistic Regression (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `stack_method="predict_proba"`)

| Ensemble (Baseline Defaults) | CV Acc | CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Soft Voting Ensemble** | 0.9906 | 0.9927 | 0.9998 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0057 |
| **Stacking Ensemble** | 0.9906 | 0.9927 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0023 |

- Saved pipelines: `saved_models/ckd_soft_voting_ensemble.joblib`, `saved_models/ckd_stacking_ensemble.joblib`.
