# CKD Model — Complete Data Leakage & Performance Audit Report

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Module Audited:** `machine_learning/ckd/`  
**Audited Model:** `Soft Voting (Tuned)` (`saved_models/ckd_model.joblib`)  
**Audit Script:** `audit/run_ckd_audit.py`

---

## Overall Conclusion: **AUDIT PASSED WITH WARNINGS**

No confirmed data leakage was found in train-test splitting, preprocessing, cross-validation, hyperparameter tuning, or held-out test evaluation. However, reliability warnings apply because the UCI CKD cohort is small (`400` rows), strongly separable by individual lab markers (`hemo`, `pcv`, `sc`, `sg`), and has high missingness in several columns—so a `1.0000` score on an 80-row test split does **not** establish clinical validity on external hospital data.

---

## Audit Summary Table

| Audit Area | Status | Findings |
|---|---|---|
| Train-test leakage | **PASS** | `train_test_split` (`80/20`, `random_state=42`, `stratify=y`) executes in `preprocessing/preprocess.py` before fitting any imputer, `StandardScaler`, or `OneHotEncoder`. `X_test` (`80` rows) is never used during training or tuning. |
| CV leakage | **PASS** | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` is used with full `Pipeline` objects in `cross_validate` and `GridSearchCV`, fitting preprocessing inside each fold. `StackingClassifier` uses out-of-fold `predict_proba`. |
| Dataset leakage | **WARNING** | `id` and `classification` are properly excluded from the 24 input features. However, `kidney_disease.csv` is block-ordered by class (`id`–target correlation `-0.8385`) and contains strong univariate predictors (`hemo` AUC `0.9688`, `pcv` `0.9524`, `sc` `0.9227`, `sg` `0.9213`), making this single-cohort dataset unusually easy to separate. |
| Duplicate records | **PASS** | `0` full-row duplicates, `0` duplicates excluding `id`, `0` cleaned-feature duplicates, `0` train-test index overlaps, `0` cross-split exact feature duplicates, and `3` test rows within Euclidean distance `< 1.0` of training rows. |
| Target encoding | **PASS** | `classification` normalized cleanly (`{'ckd': 248, 'notckd': 150, 'ckd\t': 2}` → `{'ckd': 250, 'notckd': 150}`, `0` dropped). Positive class consistently mapped to `ckd = 1` (`62.5%` in both train and test). |
| Model evaluation | **PASS** | Independent re-evaluation of `ckd_model.joblib` on `80` held-out test rows matched `ckd_final_evaluation.json` exactly (`Accuracy=1.0`, `Precision=1.0`, `Recall=1.0`, `F1=1.0`, `ROC-AUC=1.0`, `PR-AUC=1.0`, `Brier=0.0065`, `CM=[[30, 0], [0, 50]]`). |
| SHAP/LIME verification | **PASS** | `explainability/explain.py` explains `Soft Voting (Tuned)` using `KernelExplainer` (`34` encoded features) and `LimeTabularExplainer` (`24` raw features); Test Sample `#48` actual label (`1`) and `P(CKD)=0.9987` match `ckd_model.joblib`. |
| Independent evaluation | **PASS WITH WARNINGS** | 50-fold `RepeatedStratifiedKFold(5, 10, random_state=42)` on `320` training rows: **Accuracy `0.9944 ± 0.0107`** (min `0.9531`), **F1 `0.9956 ± 0.0084`** (min `0.9639`), **ROC-AUC `1.0000 ± 0.0002`** (min `0.9990`). |

---

## Detailed Warning Explanations & Recommendations

1. **Small Single-Cohort Dataset & High Separability (`dataset/kidney_disease.csv`)**
   - **What happened:** Strong univariate lab markers (`hemo` AUC `0.9688`, `pcv` `0.9524`, `sc` `0.9227`, `sg` `0.9213`) and `400` total rows (`80` test rows) allow multiple models to score `0.98–1.00`. Meanwhile, 50-fold repeated CV shows individual folds can dip to `0.9531` accuracy.
   - **Why it matters:** A `100%` score on one `80`-row test split can create overconfidence; external hospital cohorts with different demographics, lab equipment, or borderline CKD stages will likely show lower performance.
   - **Recommended correction (future phase):** Validate `ckd_model.joblib` on an independent external CKD dataset before any clinical-grade claims, and monitor calibration/missing-value sensitivity in deployment.
