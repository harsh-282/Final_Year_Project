# Dataset & Experiment Comparison: Original UCI CKD (400) vs. Combined V1 (10,400)

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction

---

## 1. Dataset & Provenance Comparison

| Attribute | Experiment 1: Original UCI CKD (`400`) | Experiment 2: Combined V1 (`10,400`) |
|---|---|---|
| **Dataset File** | `kidney_disease.csv` | `kidney_disease_dataset_10400.csv` |
| **Dimensions** | `400` rows × `26` columns (`id` + `24` features + `classification`) | `10,400` rows × `25` columns (`24` features + `classification`, `id` already removed) |
| **Target Distribution** | `ckd`: `250` (`62.5%`), `notckd`: `150` (`37.5%`) | `ckd`: `6,500` (`62.5%`), `notckd`: `3,900` (`37.5%`) |
| **Top Missing Features** | `rbc` (`38.0%`), `rc` (`32.75%`), `wc` (`26.5%`), `pot` (`22.0%`), `sod` (`21.75%`) | `rbc` (`37.49%`), `rc` (`33.45%`), `wc` (`26.18%`), `pot` (`22.38%`), `sod` (`21.96%`) |
| **Duplicates** | `0` exact duplicates | `0` exact duplicates, `0` feature-only duplicates |
| **Provenance / Overlap** | Original UCI CKD dataset | **Nested/Overlapping:** All `400` original UCI CKD records appear verbatim inside `10,400` |

> **Important Research Condition:** Because all `400` original UCI CKD records are embedded verbatim inside `kidney_disease_dataset_10400.csv`, Experiments 1 and 2 are **nested/overlapping**, not statistically independent. High metrics on overlapping/expanded records do not establish independent external clinical generalization.

---

## 2. Preprocessing & Imputation Comparison

- **Preprocessing:** `SimpleImputer(strategy="median")` + `StandardScaler()` on `14` numerical/ordinal features (`age`, `bp`, `sg`, `al`, `su`, `bgr`, `bu`, `sc`, `sod`, `pot`, `hemo`, `pcv`, `wc`, `rc`); `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` on `10` categorical features (`rbc`, `pc`, `pcc`, `ba`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane`) → `34` transformed features (`8,320` train / `2,080` test).
- **Median vs. KNN (`k=5`, distance) Imputation (5-fold CV):** `SimpleImputer(median)` outperformed `KNNImputer` on both Logistic Regression (`0.9987` vs `0.9980` CV Acc) and Random Forest (`0.9995` vs `0.9992` CV Acc), so Median imputation was retained.

---

## 3. Model Performance Comparison

| Metric | Experiment 1: Original (`400`) — **Soft Voting (Tuned)** | Experiment 2: Combined V1 (`10,400`) — **Random Forest (Tuned)** |
|---|---:|---:|
| **5-Fold CV Accuracy** | `0.9969` | `0.9996 ± 0.0005` |
| **5-Fold CV F1-Score** | `0.9975` | `0.9997 ± 0.0004` |
| **5-Fold CV ROC-AUC** | `1.0000` | `1.0000 ± 0.0000` |
| **Held-Out Test Accuracy** | `1.0000` (`80` rows) | `0.9981` (`2,080` rows) |
| **Held-Out Test Precision** | `1.0000` | `0.9992` |
| **Held-Out Test Recall** | `1.0000` | `0.9977` |
| **Held-Out Test F1-Score** | `1.0000` | `0.9985` |
| **Held-Out Test ROC-AUC** | `1.0000` | `1.0000` |
| **Held-Out Test PR-AUC** | `1.0000` | `1.0000` |
| **Held-Out Test Brier** | `0.0065` | `0.0018` |

---

## 4. Model Selection & XAI Summary (Combined V1)
- **Selected Model:** **Random Forest (Tuned)** (`n_estimators=250`, `max_depth=None`, `min_samples_split=2`) selected by highest 5-fold CV ROC-AUC (`1.0000`), highest CV F1 (`0.9997 ± 0.0004`), and highest CV Accuracy (`0.9996 ± 0.0005`).
- **Soft Voting (Tuned) & Stacking (Tuned):** Both achieved `1.0000` CV ROC-AUC and `0.9995 ± 0.0003` CV F1 (`Test F1`: `0.9985` and `0.9988`, respectively).
- **SHAP (`TreeExplainer`) & LIME (`LimeTabularExplainer`):** Both explain model behavior (not medical causation); top global SHAP drivers include `hemo`, `sg`, `al`, `sc`, and `dm`.
