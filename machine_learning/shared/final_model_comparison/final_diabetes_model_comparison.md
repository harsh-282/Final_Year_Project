# Final Model Comparison & Selection Report — Diabetes Prediction

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Module:** `machine_learning/diabetes/`  
**Experiments Compared:**
1. **Original PIMA** (`machine_learning/diabetes/`) — `768` records
2. **Combined V1** (`machine_learning/diabetes/experiments/combined_v1_10768/`) — `10,768` records
3. **Combined V2** (`machine_learning/diabetes/experiments/combined_v2_45000/`) — `45,768` records

> **Comparability Limitation:** Each dataset version has its own stratified 80/20 held-out test split (`154`, `2,154`, and `9,154` rows) and nested/overlapping synthetic expansion. Therefore, held-out test scores are **not** directly comparable on an identical external patient cohort, and higher V2 scores do not by themselves establish superior real-world clinical generalization.

---

## 1. Dataset Comparison

| Attribute | Original PIMA (`768`) | Combined V1 (`10,768`) | Combined V2 (`45,768`) |
|---|---:|---:|---:|
| **CSV File** | `pima-indians-diabetes.csv` | `diabetes_dataset_10768.csv` | `diabetes_dataset_45768.csv` |
| **Total Records** | `768` | `10,768` | `45,768` |
| **Input Features** | `8` | `8` | `8` |
| **Outcome = 0 (No Diabetes)** | `500` (`65.10%`) | `7,011` (`65.11%`) | `29,796` (`65.10%`) |
| **Outcome = 1 (Diabetes)** | `268` (`34.90%`) | `3,757` (`34.89%`) | `15,972` (`34.90%`) |
| **Explicit NaNs** | `0` | `0` | `0` |
| **Biological Zeros (`Insulin` / `SkinThickness`)** | `48.70%` / `29.56%` | `~48.7%` / `~29.6%` | `48.64%` / `29.55%` |
| **Exact / Feature Duplicates** | `0` / `0` | `0` / `0` | `0` / `0` |
| **Overlap / Provenance** | Original UCI PIMA cohort | Embeds all `768` PIMA rows + `10,000` synthetic/augmented rows | Embeds all `10,768` V1 rows (`768` PIMA) verbatim + `35,000` synthetic/augmented rows |

---

## 2. Preprocessing Comparison

- **Missing-Value & Zero Handling:** All three versions treat biological zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` as `NaN` while preserving valid zeros in `Pregnancies` and `Outcome`.
- **Imputation & Scaling:** All three versions use `SimpleImputer(strategy="median")` + `StandardScaler()` fitted strictly on training data (`X_train`) inside Scikit-learn `Pipeline`s. Median imputation outperformed `KNNImputer(k=5)` in all three versions (`imputation_comparison.csv`).
- **Train / Test Split (`80/20` stratified, `random_state=42`):**
  - Original: `614` train / `154` test (`8` features)
  - Combined V1: `8,614` train / `2,154` test (`8` features)
  - Combined V2: `36,614` train / `9,154` test (`8` features)

---

## 3. Individual Algorithm Comparison (6 Baselines)

| Algorithm | Original (`768`) CV AUC / Test F1 / Test AUC | Combined V1 (`10,768`) CV AUC / Test F1 / Test AUC | Combined V2 (`45,768`) CV AUC / Test F1 / Test AUC |
|---|---|---|---|
| **Logistic Regression** | `0.8434` / `0.5455` / `0.8130` | `0.8535` / `0.6724` / `0.8535` | `0.8432` / `0.6446` / `0.8476` |
| **Decision Tree** | `0.6510` / `0.5149` / `0.6357` | `0.6895` / `0.5809` / `0.6760` | `0.9188` / `0.7888` / `0.9260` |
| **Random Forest** | `0.8154` / `0.6535` / `0.8181` | `0.8565` / `0.6958` / `0.8581` | `0.9810` / `0.9182` / `0.9845` |
| **SVM (RBF / Nyström RBF in V2)** | `0.8333` / `0.6000` / `0.7964` | `0.8454` / `0.6807` / `0.8478` | `0.9112` / `0.7532` / `0.9156` |
| **KNN** | `0.7843` / `0.6346` / `0.7899` | `0.8066` / `0.6423` / `0.8084` | `0.9766` / `0.9190` / `0.9790` |
| **XGBoost** | `0.7823` / `0.6400` / `0.8057` | `0.8462` / `0.6700` / `0.8497` | `0.9639` / `0.8738` / `0.9697` |

---

## 4. Ensemble, Tuning & Overall Performance Comparison

| Evaluation Criteria | Original (`768`) | Combined V1 (`10,768`) | Combined V2 (`45,768`) |
|---|---|---|---|
| **Dataset Size** | `768` (`614` / `154`) | `10,768` (`8,614` / `2,154`) | `45,768` (`36,614` / `9,154`) |
| **Best Individual Model** | Random Forest (CV AUC `0.8154`, Test F1 `0.6535`) | Tuned XGBoost (CV AUC `0.8654`, Test F1 `0.6863`) | Tuned Random Forest (CV AUC `0.9849`, Test F1 `0.9246`) |
| **Best Ensemble Model** | Soft Voting (CV AUC `0.8292`, Test F1 `0.6465`) | Stacking (Tuned) (CV AUC `0.8669`, Test F1 `0.6930`) | Stacking (Tuned) (CV AUC `0.9865`, Test F1 `0.9253`) |
| **Selected Final Model** | **Random Forest** | **Stacking (Tuned)** | **Stacking (Tuned)** |
| **CV ROC-AUC** | `0.8154` | `0.8669 ± 0.0072` | `0.9865 ± 0.0005` |
| **CV F1-score** | `0.6330 ± 0.0192` | `0.6931 ± 0.0108` | `0.9168 ± 0.0020` |
| **Test Accuracy** | `0.7727` | `0.8018` | `0.9481` |
| **Test Precision** | `0.7021` | `0.7543` | `0.9296` |
| **Test Recall** | `0.6111` | `0.6410` | `0.9211` |
| **Test F1-score** | `0.6535` | `0.6930` | `0.9253` |
| **Test ROC-AUC** | `0.8181` | `0.8653` | `0.9889` |
| **Test PR-AUC** | `0.6989` | `0.7957` | `0.9817` |
| **Brier Score** | `0.1632` | `0.1386` | `0.0372` |
| **SHAP / LIME Completed** | Yes / Yes (`TreeExplainer` + `LIME`) | Yes / Yes (`KernelExplainer` + `LIME`) | Yes / Yes (`KernelExplainer` + `LIME`) |
| **Model Verification** | **PASS** | **PASS** (`ALL_TESTS_PASSED`) | **PASS** |
| **Leakage Audit** | N/A (separate audit not created; verified leak-free pipeline) | N/A (separate audit not created; verified leak-free pipeline) | **AUDIT PASSED WITH WARNINGS** |

- **Hyperparameter Tuning Effect:** Tuning improved CV ROC-AUC in V1 (XGBoost `0.8462` → `0.8654`; Stacking `0.8650` → `0.8669`) and in V2 (Random Forest `0.9810` → `0.9849`; Stacking `0.9842` → `0.9865`). In Original (`768`), default Random Forest outperformed Soft Voting (`0.6535` vs `0.6465` Test F1) and Stacking (`0.5455` Test F1).

---

## 5. Explainable AI (SHAP & LIME) Comparison

- **Top 5 Global SHAP Features:**
  - **Original (`TreeExplainer`):** `Glucose` (`0.13532`), `BMI` (`0.07532`), `Age` (`0.05506`), `DiabetesPedigreeFunction` (`0.04118`), `Insulin` (`0.03414`)
  - **Combined V1 (`KernelExplainer`):** `Glucose` (`0.17428`), `BMI` (`0.05236`), `Age` (`0.04791`), `DiabetesPedigreeFunction` (`0.04424`), `Pregnancies` (`0.01914`)
  - **Combined V2 (`KernelExplainer`):** `Glucose` (`0.17023`), `Age` (`0.07859`), `DiabetesPedigreeFunction` (`0.06019`), `BMI` (`0.05690`), `Pregnancies` (`0.04503`)
- **Consistency:** `Glucose`, `BMI`, `Age`, and `DiabetesPedigreeFunction` remain the top 4 drivers across all three versions (note: statistical model attribution ≠ medical causation).

---

## 6. Leakage, Data Reliability & Final Recommendation

- **Audit Findings (V2):** Zero pipeline, CV, or stacking leakage (`3×2` Repeated CV AUC `0.9860 ± 0.0004`). However, V2 embeds all `10,768` V1 rows and `768` PIMA rows verbatim, adds `35,000` synthetic/augmented rows, and has `168` test rows within Euclidean NN distance `<= 0.1` of `X_train`. Notice that KNN/RF jumped from `~0.80–0.86` AUC in PIMA/V1 to `~0.98` in V2, a classic signature of dense synthetic manifold interpolation rather than independent patient signal.
- **Recommended Final Experimental Model:** **Retain Original PIMA `Random Forest` (`diabetes_final_model.joblib`) as the primary clinically defensible baseline**, with **Combined V1 `Stacking (Tuned)` (`0.8669` CV AUC, `0.8653` Test AUC, `0.1386` Brier)** as the best-calibrated expanded experimental model.
- **Why V2 (`Stacking (Tuned)`) is NOT selected for deployment yet:** Despite its `0.9889` Test AUC, its score inflation is driven by `35,000` synthetic/augmented rows and `168` near-duplicate train-test neighbors. Real external hospital validation is required before promoting any combined model.
