# Heart Disease — Final Model Audit (Step 10)

- **Selected Final Model:** `Logistic Regression (C=0.1)` (saved at `saved_models/heart_model.joblib`)
- **Metadata:** `saved_models/heart_model_metadata.json`
- **Selection Basis:** Highest **Training 5-Fold CV ROC-AUC (`0.9099`)** without using the held-out test set for model selection; strong test generalization (`Acc 0.8689`, `Rec 0.9286`, `F1 0.8667`, `ROC-AUC 0.9610`, `PR-AUC 0.9446`, `Brier 0.0873`).
- **Verification (`testing/test_final_model.py`):** **All 10 checks passed** — Joblib load, 13 expected features in exact order, valid synthetic predictions & probability sums (`1.0000`), 100% reload parity across `61` held-out test rows, and clean rejection of missing, non-numeric, and wrong-count inputs.
- **Alternative Ensembles Retained:** `heart_soft_voting_tuned.joblib` and `heart_stacking_tuned.joblib`.
- **Academic Notice:** Research prototype only; **not medically validated**.
