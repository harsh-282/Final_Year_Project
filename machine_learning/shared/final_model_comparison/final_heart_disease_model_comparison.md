# Final Model Comparison & Selection Report — Heart Disease Prediction

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction  
**Module:** `machine_learning/heart_disease/`  
**Experiments Compared:**
1. **Original Cleveland** (`machine_learning/heart_disease/`) — `303` records
2. **Combined V1** (`machine_learning/heart_disease/experiments/combined_v1_10303/`) — `10,303` records
3. **Combined V2** (`machine_learning/heart_disease/experiments/combined_v2_45000/`) — `45,303` records

> **Comparability Limitation:** Each version uses its own stratified 80/20 test split (`61`, `2,061`, and `9,061` rows) and nested/overlapping synthetic expansion. Held-out test scores are not directly comparable on an independent external cohort.

---

## 1. Dataset Comparison

| Attribute | Original Cleveland (`303`) | Combined V1 (`10,303`) | Combined V2 (`45,303`) |
|---|---:|---:|---:|
| **CSV File** | `heart_disease_cleveland.csv` | `heart_disease_dataset_10303.csv` | `heart_disease_dataset_45303.csv` |
| **Total Records** | `303` | `10,303` | `45,303` |
| **Input Features** | `13` | `13` | `13` |
| **Target = 0 (No Heart Disease)** | `164` (`54.13%`) | `5,577` (`54.13%`) | `24,521` (`54.13%`) |
| **Target = 1 (Heart Disease)** | `139` (`45.87%`) | `4,726` (`45.87%`) | `20,782` (`45.87%`) |
| **Missing Values (`ca` / `thal`)** | `4` (`1.32%`) / `2` (`0.66%`) | `128` (`1.24%`) / `58` (`0.56%`) | `598` (`1.32%`) / `299` (`0.66%`) |
| **Valid Zero Handling** | `sex`, `fbs`, `restecg`, `exang`, `oldpeak`, `ca`, `target` | Same | Same |
| **Exact / Feature Duplicates** | `0` / `0` | `0` / `0` | `0` / `0` |
| **Overlap / Provenance** | Original UCI Cleveland cohort | `297/297` non-null Cleveland rows + `10,000` expanded rows | `10,303/10,303` V1 rows (`297` non-null Cleveland) + `35,000` synthetic/augmented rows |

---

## 2. Preprocessing Comparison

- **Pipeline:** `SimpleImputer(median)` + `StandardScaler()` for `5` numerical features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`); `SimpleImputer(most_frequent)` + `StandardScaler()` for `4` ordinal/binary features (`sex`, `fbs`, `exang`, `ca`); `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")` for `4` nominal features (`cp`, `restecg`, `slope`, `thal`) → `22` transformed features (`23` in Original depending on OHE drop/categories, `22` in V1 & V2), fitted strictly on `X_train`.
- **Train / Test Split (`80/20` stratified, `random_state=42`):**
  - Original: `242` train / `61` test
  - Combined V1: `8,242` train / `2,061` test
  - Combined V2: `36,242` train / `9,061` test

---

## 3. Individual Algorithm Comparison (6 Baselines)

| Algorithm | Original (`303`) CV AUC / Test F1 / Test AUC | Combined V1 (`10,303`) CV AUC / Test F1 / Test AUC | Combined V2 (`45,303`) CV AUC / Test F1 / Test AUC |
|---|---|---|---|
| **Logistic Regression** | `0.9065` / `0.8667` / `0.9578` | `0.9658` / `0.9036` / `0.9700` | `0.9412` / `0.8595` / `0.9381` |
| **Decision Tree** | `0.7048` / `0.7119` / `0.7235` | `0.9324` / `0.8812` / `0.9462` | `0.9825` / `0.9595` / `0.9818` |
| **Random Forest** | `0.8864` / `0.9000` / `0.9443` | `0.9637` / `0.9055` / `0.9677` | `0.9980` / `0.9754` / `0.9975` |
| **SVM (RBF / Nyström RBF in V2)** | `0.8866` / `0.9153` / `0.9567` | `0.9666` / `0.9106` / `0.9710` | `0.9899` / `0.9595` / `0.9881` |
| **KNN** | `0.8628` / `0.8667` / `0.9475` | `0.9479` / `0.8920` / `0.9507` | `0.9913` / `0.9683` / `0.9916` |
| **XGBoost** | `0.8623` / `0.8667` / `0.9221` | `0.9668` / `0.9069` / `0.9701` | `0.9954` / `0.9726` / `0.9944` |

---

## 4. Ensemble, Tuning & Overall Performance Comparison

| Evaluation Criteria | Original (`303`) | Combined V1 (`10,303`) | Combined V2 (`45,303`) |
|---|---|---|---|
| **Dataset Size** | `303` (`242` / `61`) | `10,303` (`8,242` / `2,061`) | `45,303` (`36,242` / `9,061`) |
| **Best Individual Model** | Logistic Regression (`C=0.1`) | Tuned SVM (`C=1.0, gamma=0.05`) | Random Forest (Tuned) |
| **Best Ensemble Model** | Stacking (Tuned) (CV AUC `0.9061`, Test AUC `0.9665`) | Soft Voting (Tuned) (CV AUC `0.9686`, Test AUC `0.9721`) | Random Forest (Tuned) outperformed Soft Voting (`0.9959`) & Stacking (`0.9978`) on CV AUC |
| **Selected Final Model** | **Logistic Regression (`C=0.1`)** | **Soft Voting (Tuned)** | **Random Forest (Tuned)** |
| **CV ROC-AUC** | `0.9099` | `0.9686 ± 0.0027` | `0.9980 ± 0.0003` |
| **CV F1-score** | `0.8220` | `0.9038 ± 0.0042` | `0.9760 ± 0.0020` |
| **Test Accuracy** | `0.8689` | `0.9180` | `0.9770` |
| **Test Precision** | `0.8125` | `0.9199` | `0.9748` |
| **Test Recall** | `0.9286` | `0.8995` | `0.9752` |
| **Test F1-score** | `0.8667` | `0.9096` | `0.9750` |
| **Test ROC-AUC** | `0.9610` | `0.9721` | `0.9976` |
| **Test PR-AUC** | `0.9446` | `0.9693` | `0.9972` |
| **Brier Score** | `0.0873` | `0.0635` | `0.0178` |
| **SHAP / LIME Completed** | Yes / Yes (`LinearExplainer` + `LIME`) | Yes / Yes (`KernelExplainer` + `LIME`) | Yes / Yes (`TreeExplainer` + `LIME`) |
| **Model Verification** | **PASS** | **PASS** | **PASS** |
| **Leakage Audit** | N/A (separate audit not created; verified leak-free pipeline) | N/A (separate audit not created; verified leak-free pipeline) | **AUDIT PASSED WITH WARNINGS** |

---

## 5. Explainable AI (SHAP & LIME) Comparison

- **Top 5 Global SHAP Features:**
  - **Original (`LinearExplainer`):** `ca`, `sex`, `exang`, `thalach`, `cp_4.0`
  - **Combined V1 (`KernelExplainer`, aggregated):** `thal` (`0.09479`), `cp` (`0.09165`), `ca` (`0.07291`), `exang` (`0.06424`), `slope` (`0.05391`)
  - **Combined V2 (`TreeExplainer`, aggregated):** `thal` (`0.14629`), `cp` (`0.14096`), `ca` (`0.10860`), `slope` (`0.07275`), `exang` (`0.06266`)
- **Consistency:** `cp`, `ca`, `thal`, and `exang` consistently rank among the strongest predictors across versions (model attribution ≠ medical causation).

---

## 6. Leakage, Data Reliability & Final Recommendation

- **Audit Findings (V2):** Zero pipeline, CV, or stacking leakage (`3×2` Repeated CV AUC `0.9980 ± 0.0002`). However, V2 embeds all `10,303` V1 rows and `297` non-null Cleveland rows verbatim, adds `35,000` synthetic/augmented rows, and has **`1,531` test rows within Euclidean NN distance `<= 0.1` of `X_train`** (`min = 0.0192`, `median = 0.1564`), explaining why tree/KNN models jump to `0.998` AUC while Logistic Regression drops to `0.9412`.
- **Recommended Final Experimental Model:** **Retain Original Cleveland `Logistic Regression` (`heart_model.joblib`) as the most clinically defensible model for the live research prototype**, with **Combined V1 `Soft Voting (Tuned)` (`0.9686` CV AUC, `0.9721` Test AUC, `0.0635` Brier)** as the strongest expanded experimental ensemble.
- **Why V2 (`Random Forest (Tuned)`) is NOT selected for deployment:** `1,531` near-duplicate train-test pairs (`dist <= 0.1`) and `35,000` synthetic/augmented records artificially inflate tree-based memorization (`0.9976` Test AUC). External hospital cohort validation is required before replacing `heart_model.joblib`.
