# Heart Disease — Ensemble Learning Report (Step 7)

**Script:** `training/ensemble.py`  
**Base Estimators:** Logistic Regression, Random Forest, SVM (`probability=True`), XGBoost  
**Meta-Learner (Stacking):** Logistic Regression (out-of-fold `predict_proba`, `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`)

| Ensemble (Baseline Defaults) | CV Acc | CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Soft Voting Ensemble** | 0.8097 | 0.7841 | 0.8941 | **0.9016** | **0.8438** | 0.9643 | **0.9000** | 0.9491 | 0.9029 | 0.0855 |
| **Stacking Ensemble** | **0.8264** | **0.8046** | **0.8990** | 0.8852 | 0.8182 | 0.9643 | 0.8852 | **0.9535** | **0.9066** | **0.0844** |

- Saved pipelines: `saved_models/heart_soft_voting_ensemble.joblib`, `saved_models/heart_stacking_ensemble.joblib`.
- Neither default ensemble surpassed baseline Logistic Regression on training CV ROC-AUC (`0.9065`), demonstrating that ensembles do not automatically outperform well-regularized linear models on small structured datasets.
