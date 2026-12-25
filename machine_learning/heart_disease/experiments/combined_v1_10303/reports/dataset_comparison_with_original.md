# Dataset & Experiment Comparison: Original Cleveland (303) vs. Combined V1 (10,303)

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction

---

## 1. Dataset & Provenance Comparison

| Attribute | Experiment 1: Original Cleveland (`303`) | Experiment 2: Combined V1 (`10,303`) |
|---|---|---|
| **Dataset File** | `heart_disease_cleveland.csv` | `heart_disease_dataset_10303.csv` |
| **Dimensions** | `303` rows × `14` columns (`13` features) | `10,303` rows × `14` columns (`13` features) |
| **Target Distribution** | `0`: `164` (`54.13%`), `1`: `139` (`45.87%`) | `0`: `5,577` (`54.13%`), `1`: `4,726` (`45.87%`) |
| **Missing Values** | `ca`: `4` (`1.32%`), `thal`: `2` (`0.66%`) | `ca`: `128` (`1.24%`), `thal`: `58` (`0.56%`) |
| **Duplicate Rows** | `0` | `0` |
| **Zero Values** | Valid zeros only (`sex`, `fbs`, `restecg`, `exang`, `oldpeak`, `ca`, `target`) | Valid zeros only (same clinical columns; zero-to-NaN not needed) |
| **Provenance / Overlap** | Original UCI Cleveland cohort | **Nested/Overlapping:** `297` of `297` non-null Cleveland rows appear verbatim inside `10,303` |

> **Important Provenance Note:** Because `297` non-null original Cleveland records appear verbatim inside `heart_disease_dataset_10303.csv`, Experiments 1 and 2 are **nested/overlapping**, not statistically independent. The expanded `10,000` records follow the Cleveland schema/ranges and should not be claimed as independent external hospital patients or as proof that larger sample size alone improves clinical validity.

---

## 2. Preprocessing & Modeling Comparison

- **Preprocessing (Shared Design):** `SimpleImputer(strategy="median")` + `StandardScaler()` for 5 numerical features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`); `SimpleImputer(strategy="most_frequent")` + `StandardScaler()` for 4 ordinal/binary features (`sex`, `fbs`, `exang`, `ca`); `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` for 4 nominal features (`cp`, `restecg`, `slope`, `thal`) → `22` transformed features (`8,242` train / `2,061` test).
- **Imputation Study (Combined V1 CV):** `SimpleImputer(median + most_frequent)` matched `KNNImputer(k=5, dist)` identically (`0.9658` CV ROC-AUC for Logistic Regression; `0.9637` for Random Forest), so the simpler median baseline was retained.

| Metric | Experiment 1: Original (`303`) — **Logistic Regression (`C=0.1`)** | Experiment 2: Combined V1 (`10,303`) — **Soft Voting (Tuned)** |
|---|---:|---:|
| **5-Fold CV Accuracy** | `0.8428` | `0.9122 ± 0.0032` |
| **5-Fold CV F1-Score** | `0.8220` | `0.9038 ± 0.0042` |
| **5-Fold CV ROC-AUC** | `0.9099` | `0.9686 ± 0.0027` |
| **Held-Out Test Accuracy** | `0.8689` (`61` rows) | `0.9180` (`2,061` rows) |
| **Held-Out Test Precision** | `0.8125` | `0.9199` |
| **Held-Out Test Recall** | `0.9286` | `0.8995` |
| **Held-Out Test F1-Score** | `0.8667` | `0.9096` |
| **Held-Out Test ROC-AUC** | `0.9610` | `0.9721` |
| **Held-Out Test PR-AUC** | `0.9446` | `0.9693` |
| **Held-Out Test Brier** | `0.0873` | `0.0635` |

---

## 3. Ensemble & Individual Model Findings (Combined V1)

- **Best Tuned Individual Model:** **SVM** (`C=1.0, gamma=0.05`) achieved CV ROC-AUC `0.9682` (Test F1 `0.9135`, Test ROC-AUC `0.9725`, Brier `0.0611`).
- **Soft Voting (Tuned):** Achieved the highest 5-fold CV ROC-AUC (`0.9686 ± 0.0027`), CV Accuracy (`0.9122`), and CV F1 (`0.9038`), and was selected as the Combined V1 final model (`heart_disease_final_model.joblib`).
- **Stacking (Tuned):** Achieved CV ROC-AUC `0.9684` (Test F1 `0.9114`, Test ROC-AUC `0.9721`, Brier `0.0618`).
- **Explainability (SHAP & LIME):** SHAP `KernelExplainer` identified `thal` (`0.09742`) and `cp` (`0.09203`) as top global contributors on the 13-feature aggregated space, with consistent local attributions from `LimeTabularExplainer` for Sample 0 (`cp`, `exang`, `sex`, `thal`).
