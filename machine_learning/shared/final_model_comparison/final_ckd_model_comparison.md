# Final Model Comparison & Selection Report — Chronic Kidney Disease (CKD) Prediction

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Module:** `machine_learning/ckd/`  
**Experiments Compared:**
1. **Original UCI CKD** (`machine_learning/ckd/`) — `400` records
2. **Combined V1** (`machine_learning/ckd/experiments/combined_v1_10400/`) — `10,400` records
3. **Combined V2** (`machine_learning/ckd/experiments/combined_v2_45000/`) — `45,400` records

> **Comparability Limitation:** Each version has its own stratified 80/20 test split (`80`, `2,080`, and `9,080` rows), and V1/V2 embed all `400` original UCI CKD records verbatim plus synthetic/augmented records. Near-perfect scores (`ROC-AUC = 1.0000`) do not establish independent clinical generalization.

---

## 1. Dataset Comparison

| Attribute | Original UCI CKD (`400`) | Combined V1 (`10,400`) | Combined V2 (`45,400`) |
|---|---:|---:|---:|
| **CSV File** | `kidney_disease.csv` | `kidney_disease_dataset_10400.csv` | `kidney_disease_dataset_45400.csv` |
| **Total Records** | `400` | `10,400` | `45,400` |
| **Input Features (`id` excluded)** | `24` | `24` | `24` |
| **Target = 1 (`ckd`)** | `250` (`62.50%`) | `6,500` (`62.50%`) | `28,375` (`62.50%`) |
| **Target = 0 (`notckd`)** | `150` (`37.50%`) | `3,900` (`37.50%`) | `17,025` (`37.50%`) |
| **Top Missingness (`rbc` / `rc` / `wc`)** | `38.00%` / `32.75%` / `26.50%` | `37.49%` / `33.45%` / `26.18%` | `37.65%` / `32.42%` / `25.96%` |
| **Valid Zero Handling** | `al = 0`, `su = 0` preserved | Same | Same |
| **Exact / Feature Duplicates** | `0` / `0` | `0` / `0` | `0` / `0` |
| **Overlap / Provenance** | Original UCI CKD cohort | `400/400` original rows + `10,000` expanded rows | `10,400/10,400` V1 rows (`400/400` original) + `35,000` synthetic/augmented rows |

---

## 2. Preprocessing Comparison

- **Pipeline:** `SimpleImputer(median)` + `StandardScaler()` on `14` numerical/ordinal features (`age`, `bp`, `sg`, `al`, `su`, `bgr`, `bu`, `sc`, `sod`, `pot`, `hemo`, `pcv`, `wc`, `rc`); `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")` on `10` categorical features (`rbc`, `pc`, `pcc`, `ba`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane`) → `34` transformed features, fitted strictly on `X_train`.
- **Train / Test Split (`80/20` stratified, `random_state=42`):**
  - Original: `320` train / `80` test (`34` transformed features)
  - Combined V1: `8,320` train / `2,080` test (`34` transformed features)
  - Combined V2: `36,320` train / `9,080` test (`34` transformed features)

---

## 3. Individual Algorithm Comparison (6 Baselines)

| Algorithm | Original (`400`) CV AUC / Test F1 / Test AUC | Combined V1 (`10,400`) CV AUC / Test F1 / Test AUC | Combined V2 (`45,400`) CV AUC / Test F1 / Test AUC |
|---|---|---|---|
| **Logistic Regression** | `1.0000` / `0.9899` / `1.0000` | `1.0000` / `0.9985` / `1.0000` | `1.0000` / `0.9996` / `1.0000` |
| **Decision Tree** | `0.9592` / `0.9796` / `0.9800` | `0.9948` / `0.9900` / `0.9920` | `0.9983` / `0.9988` / `0.9986` |
| **Random Forest** | `0.9994` / `1.0000` / `1.0000` | `1.0000` / `0.9988` / `1.0000` | `1.0000` / `0.9998` / `1.0000` |
| **SVM (RBF / Nyström RBF in V2)** | `1.0000` / `0.9796` / `1.0000` | `1.0000` / `0.9985` / `1.0000` | `1.0000` / `0.9999` / `1.0000` |
| **KNN** | `0.9940` / `0.9691` / `0.9900` | `0.9980` / `0.9871` / `0.9961` | `0.9995` / `0.9982` / `0.9994` |
| **XGBoost** | `0.9983` / `0.9899` / `1.0000` | `1.0000` / `0.9977` / `0.9999` | `1.0000` / `0.9996` / `1.0000` |

---

## 4. Ensemble, Tuning & Overall Performance Comparison

| Evaluation Criteria | Original (`400`) | Combined V1 (`10,400`) | Combined V2 (`45,400`) |
|---|---|---|---|
| **Dataset Size** | `400` (`320` / `80`) | `10,400` (`8,320` / `2,080`) | `45,400` (`36,320` / `9,080`) |
| **Best Individual Model** | Logistic Regression / Random Forest (`1.0000` AUC) | Random Forest (Tuned) | Random Forest (Tuned) |
| **Best Ensemble Model** | Soft Voting (Tuned) (`1.0000` CV AUC, `1.0000` Test F1) | Soft Voting / Stacking (Tuned) (`0.9995` CV F1) | Soft Voting / Stacking (Tuned) (`0.9998` CV F1) |
| **Selected Final Model** | **Soft Voting (Tuned)** | **Random Forest (Tuned)** | **Random Forest (Tuned)** |
| **CV ROC-AUC** | `1.0000` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` |
| **CV F1-score** | `0.9975` | `0.9997 ± 0.0004` | `0.9998 ± 0.0001` |
| **Test Accuracy** | `1.0000` | `0.9981` | `0.9998` |
| **Test Precision** | `1.0000` | `0.9992` | `0.9998` |
| **Test Recall** | `1.0000` | `0.9977` | `0.9998` |
| **Test F1-score** | `1.0000` | `0.9985` | `0.9998` |
| **Test ROC-AUC** | `1.0000` | `1.0000` | `1.0000` |
| **Test PR-AUC** | `1.0000` | `1.0000` | `1.0000` |
| **Brier Score** | `0.0065` | `0.0018` | `0.0003` |
| **SHAP / LIME Completed** | Yes / Yes (`KernelExplainer` + `LIME`) | Yes / Yes (`TreeExplainer` + `LIME`) | Yes / Yes (`TreeExplainer` + `LIME`) |
| **Model Verification** | **PASS** | **PASS** | **PASS** |
| **Leakage Audit** | **AUDIT PASSED WITH WARNINGS** | **AUDIT PASSED WITH WARNINGS** | **AUDIT PASSED WITH WARNINGS** |

---

## 5. Explainable AI (SHAP & LIME) Comparison

- **Top 5 Global SHAP Features:**
  - **Original (`KernelExplainer`):** `hemo` (`0.09686`), `sg` (`0.09282`), `al` (`0.04579`), `pcv` (`0.04131`), `sc` (`0.04013`)
  - **Combined V1 (`TreeExplainer`, aggregated):** `htn` (`0.07260`), `hemo` (`0.06164`), `sg` (`0.06092`), `al` (`0.05717`), `dm` (`0.05567`)
  - **Combined V2 (`TreeExplainer`, aggregated):** `hemo` (`0.07070`), `htn` (`0.06775`), `sg` (`0.06400`), `dm` (`0.05514`), `sc` (`0.05319`)
- **Consistency:** `hemo`, `sg`, `al`, `sc`, `htn`, and `dm` consistently dominate across all three dataset versions (statistical feature contribution ≠ medical causation).

---

## 6. Leakage, Data Reliability & Final Recommendation

- **Audit Findings (All 3 Versions):** Zero confirmed code, preprocessing, CV, or stacking leakage across Original, V1, and V2. All three audits returned **AUDIT PASSED WITH WARNINGS** because UCI CKD exhibits very strong clinical separability (`hemo` `r = -0.77`, `pcv` `r = -0.75`, `sg` `r = -0.74`) and V1/V2 add `10,000`–`35,000` synthetic/augmented rows (`460` V2 test rows within Euclidean NN distance `<= 0.1` of `X_train`), producing `ROC-AUC = 1.0000`.
- **Recommended Final Experimental Model:** **Retain Original UCI CKD `Soft Voting (Tuned)` (`ckd_model.joblib`)** as the primary reference model for the live academic prototype (already wired and verified `46/46 PASS` with Flask), or **Combined V1 `Random Forest (Tuned)`** if a fast single-tree `TreeExplainer` model trained on `10,400` rows is preferred experimentally.
- **Why V2 is NOT promoted automatically:** V2 (`45,400`) adds `35,000` synthetic/augmented records without adding independent external patient evidence, and `0.9998` Test F1 vs `0.9985` (V1) / `1.0000` (Original) offers no proven real-world clinical advantage.
