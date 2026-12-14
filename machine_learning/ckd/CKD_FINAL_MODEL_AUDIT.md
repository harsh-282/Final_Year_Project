# CKD — Final Model Audit (Step 10)

- **Selected Final Model:** `Soft Voting (Tuned)` (`LR + RF + SVM + XGBoost`)
- **Saved Model:** `saved_models/ckd_model.joblib` (includes `ColumnTransformer` preprocessing pipeline)
- **Metadata:** `saved_models/ckd_model_metadata.json`
- **Selection Basis:** Highest **Training 5-Fold CV ROC-AUC (`1.0000`)**, **CV F1 (`0.9975`)**, and **CV Accuracy (`0.9969`)** without test leakage; `1.0000` held-out test Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, and `0.0065` Brier score.
- **Verification (`testing/test_final_model.py`):** **All 12 checks passed** — Joblib load, 24 expected features in exact order, categorical & tab-cleaned synthetic inputs, valid probability sums (`1.0000`), 100% reload consistency across `80` held-out test rows, and clean rejection of missing, non-numeric, and wrong-count inputs.
- **Academic Notice:** Research prototype only; **not medically validated**.
