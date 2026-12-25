# Dataset Comparison: Original PIMA (768) vs. Combined V1 (10,768)

**Important Provenance Disclosure:**  
`diabetes_dataset_10768.csv` contains **all 768 rows of `pima-indians-diabetes.csv`** as its first 768 records (`first_768_identical = True`, `768` exact row matches), followed by `10,000` additional records whose zero-value rates (`Insulin 48.24%`, `SkinThickness 29.62%`) mirror PIMA. Therefore, **these two experiments share overlapping observations and are NOT statistically independent**, and the additional `10,000` records should not be assumed to represent an independent real-world clinical cohort.

---

## Side-by-Side Comparison

| Dimension | Experiment 1: Original PIMA (`768`) | Experiment 2: Combined V1 (`10,768`) |
|---|---|---|
| **Dataset Size** | `768` rows × `9` columns (`614` train / `154` test) | `10,768` rows × `9` columns (`8,614` train / `2,154` test) |
| **Target Distribution (`Outcome`)** | `0`: `500` (`65.10%`), `1`: `268` (`34.90%`) | `0`: `7,010` (`65.10%`), `1`: `3,758` (`34.90%`) |
| **Explicit Missing Values / Duplicates** | `0` NaNs / `0` duplicates | `0` NaNs / `0` duplicates |
| **Zero-Value Distribution (`Insulin`, `SkinThickness`, `BP`, `BMI`, `Glucose`)** | `48.70%`, `29.56%`, `4.56%`, `1.43%`, `0.65%` | `48.24%`, `29.62%`, `4.37%`, `1.48%`, `0.81%` |
| **Preprocessing Decision** | Median imputation + StandardScaler (beat KNN) | Median imputation + StandardScaler (beat KNN) |
| **Best Individual (Test F1 / ROC-AUC)** | Random Forest (`0.6535` / `0.8181`) | Random Forest baseline (`0.6958` / `0.8581`); XGBoost tuned (`0.6863` / `0.8619`, CV `0.8654`) |
| **Soft Voting (Test F1 / ROC-AUC)** | `0.6465` / `0.8220` (CV ROC-AUC `0.8292`) | Baseline `0.6943` / `0.8653`; Tuned `0.6900` / `0.8658` (CV `0.8669`) |
| **Stacking (Test F1 / ROC-AUC)** | `0.5455` / `0.8148` (CV ROC-AUC `0.8404`) | Baseline `0.7003` / `0.8653`; Tuned `0.6930` / `0.8653` (CV `0.8669`) |
| **Final Selected Model** | **Random Forest** (highest test F1 `0.6535` & Recall `0.6111`) | **Stacking (Tuned)** (highest CV ROC-AUC `0.8669`, CV F1 `0.6931`, & Test F1 `0.6930`) |
| **Top SHAP Global Drivers** | `Glucose` (`0.1353`), `BMI` (`0.0753`), `Age` (`0.0551`), `DPF` (`0.0412`) | `Glucose` (`0.1743`), `BMI` (`0.0526`), `Age` (`0.0480`), `DPF` (`0.0445`) |
| **Local SHAP & LIME Consistency** | Both highlighted high `Glucose` & `BMI` on Sample `#63` | Both highlighted high `Glucose` (`197`) & `DPF` (`1.093`) on Sample `#1779` |

## Key Takeaway
With `10,768` records (`8,614` training rows), cross-validation variance dropped sharply (`CV F1 Std` fell from `± 0.0192` to `± 0.0108`), and **Stacking (Tuned)** generalized reliably from CV (`0.8669` ROC-AUC) to the held-out test set (`0.8653` ROC-AUC, `0.6930` F1)—unlike on the `768`-row dataset where Stacking overfit/tracked linear LR on the small `154`-row test split. However, because `diabetes_dataset_10768.csv` includes the original `768` PIMA rows and mirrors its distribution, external clinical validation is still required.
