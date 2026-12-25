# Dataset & Experiment Comparison: Original Cleveland (303) vs. Combined V1 (10,303) vs. Combined V2 (45,303)

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction

---

## 1. Dataset & Provenance Comparison

| Attribute | Original Cleveland (`303`) | Combined V1 (`10,303`) | Combined V2 (`45,303`) |
|---|---|---|---|
| **Dataset File** | `heart_disease_cleveland.csv` | `heart_disease_dataset_10303.csv` | `heart_disease_dataset_45303.csv` |
| **Dimensions** | `303 × 14` (`13` features + `target`) | `10,303 × 14` | `45,303 × 14` |
| **Target Distribution** | `0`: `164` (`54.13%`), `1`: `139` (`45.87%`) | `0`: `5,577` (`54.13%`), `1`: `4,726` (`45.87%`) | `0`: `24,521` (`54.13%`), `1`: `20,782` (`45.87%`) |
| **Missing Values** | `ca`: `4` (`1.32%`), `thal`: `2` (`0.66%`) | `ca`: `128` (`1.24%`), `thal`: `58` (`0.56%`) | `ca`: `598` (`1.32%`), `thal`: `299` (`0.66%`) |
| **Duplicates** | `0` | `0` | `0` exact, `0` feature-only |
| **Provenance / Overlap** | Original UCI Cleveland cohort | Includes `297` non-null Cleveland rows | **Cumulative:** Includes all `10,303` V1 rows and `297` non-null Cleveland rows verbatim + `35,000` synthetic/augmented rows |

> **Research Condition:** Because V2 embeds all `10,303` V1 rows (and `297` non-null Cleveland rows) verbatim and adds `35,000` synthetic/augmented records preserving V1's exact class and missingness rates, the three experiments are **nested/overlapping**, not independent hospital cohorts. Higher metrics on V2 do not establish independent clinical generalization.

---

## 2. Model Performance Comparison

| Metric | Original (`303`) — **Logistic Regression** | Combined V1 (`10,303`) — **Soft Voting (Tuned)** | Combined V2 (`45,303`) — **Random Forest (Tuned)** |
|---|---:|---:|---:|
| **Held-Out Test Rows** | `61` | `2,061` | `9,061` |
| **Test Accuracy** | `0.8689` | `0.9180` | `0.9770` |
| **Test Precision** | `0.8125` | `0.9199` | `0.9748` |
| **Test Recall** | `0.9286` | `0.8995` | `0.9752` |
| **Test F1-Score** | `0.8667` | `0.9096` | `0.9750` |
| **Test ROC-AUC** | `0.9610` | `0.9721` | `0.9976` |
| **Test PR-AUC** | `0.9446` | `0.9693` | `0.9972` |
| **Test Brier Score** | `0.0873` | `0.0635` | `0.0178` |

---

## 3. Combined V2 Candidate Summary (`9,061` Held-Out Test Rows)
- **Random Forest (Tuned):** CV Acc `0.9780 ± 0.0018`, CV F1 `0.9760 ± 0.0020`, CV ROC-AUC `0.9980 ± 0.0003` (Selected Final Model).
- **Stacking (Tuned):** CV Acc `0.9784 ± 0.0021`, CV F1 `0.9765 ± 0.0023`, CV ROC-AUC `0.9978 ± 0.0004` (Test F1 `0.9757`, Test AUC `0.9972`).
- **Soft Voting (Tuned):** CV Acc `0.9783 ± 0.0018`, CV F1 `0.9763 ± 0.0020`, CV ROC-AUC `0.9959 ± 0.0007` (Test F1 `0.9754`, Test AUC `0.9946`).
