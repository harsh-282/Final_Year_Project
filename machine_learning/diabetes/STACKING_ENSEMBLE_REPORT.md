# Stacking Ensemble Report — Diabetes Module

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Script:** `machine_learning/diabetes/training/stacking_ensemble.py`  
**Saved Model:** `machine_learning/diabetes/saved_models/diabetes_stacking_ensemble.joblib`  
**Metadata:** `machine_learning/diabetes/saved_models/diabetes_stacking_metadata.json`

---

## 1. Architecture & Anti-Leakage Design
- **Base Estimators (all verified for `predict_proba()`):**
  1. `LogisticRegression(max_iter=1000, random_state=42)`
  2. `RandomForestClassifier(n_estimators=100, random_state=42)`
  3. `SVC(probability=True, random_state=42)`
  4. `XGBClassifier(random_state=42, eval_metric="logloss")`
- **Meta-Learner:** `LogisticRegression(max_iter=1000, random_state=42)`
- **Out-of-Fold Stacking:** `StackingClassifier(..., cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), stack_method="predict_proba", passthrough=False)` ensures the meta-learner trains strictly on out-of-fold probabilities rather than in-sample training predictions.
- **Preprocessing Integration:** Wrapped inside a single Scikit-learn `Pipeline` with `build_preprocessing_pipeline(feature_names)` (`SimpleImputer(strategy="median")` + `StandardScaler()`), fit strictly on `X_train` (and inside each outer CV fold).
- **Split Consistency:** Same stratified `80/20` split (`614` train / `154` test, `random_state=42`) and exact 8 features in exact order (`Pregnancies` → `Age`).

---

## 2. Observed Results

| Evaluation Scope | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Training 5-Fold CV** | 0.7833 | 0.7496 | 0.5842 | 0.6535 (± 0.0174) | 0.8404 (± 0.0206) | — | — |
| **Held-Out Test Set (`154`)** | 0.7078 | 0.6000 | 0.5000 | 0.5455 | 0.8148 | 0.6891 | 0.1742 |

- **Held-Out Test Confusion Matrix `[[TN, FP], [FN, TP]]`:** `[[82, 18], [27, 27]]`
- **Per-Class Test F1:** `No Diabetes (0)` = `0.7847` (`100` support), `Diabetes (1)` = `0.5455` (`54` support)

---

## 3. Interpretation
The Stacking Ensemble achieved the **highest training 5-fold CV metrics** (CV F1 `0.6535`, CV ROC-AUC `0.8404`), with the lowest CV F1 variance (`± 0.0174`). However, on the held-out test set it fell sharply to `0.5455` F1 and `0.5000` Recall—closely mirroring the individual Logistic Regression baseline (`Test Acc 0.7078, F1 0.5455, [[82, 18], [27, 27]]`)—likely because the Logistic Regression meta-learner weighted the well-calibrated linear base estimator (`LR`) heavily.
