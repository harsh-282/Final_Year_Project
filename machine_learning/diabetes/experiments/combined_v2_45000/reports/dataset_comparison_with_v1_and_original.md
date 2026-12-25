# Dataset & Experiment Comparison: Original PIMA (768) vs. Combined V1 (10,768) vs. Combined V2 (45,768)

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction

---

## 1. Dataset & Provenance Comparison

| Attribute | Original PIMA (`768`) | Combined V1 (`10,768`) | Combined V2 (`45,768`) |
|---|---|---|---|
| **Dataset File** | `pima-indians-diabetes.csv` | `diabetes_dataset_10768.csv` | `diabetes_dataset_45768.csv` |
| **Dimensions** | `768 × 9` (`8` features + `Outcome`) | `10,768 × 9` | `45,768 × 9` |
| **Outcome Distribution** | `0`: `500` (`65.10%`), `1`: `268` (`34.90%`) | `0`: `7,011` (`65.11%`), `1`: `3,757` (`34.89%`) | `0`: `29,796` (`65.10%`), `1`: `15,972` (`34.90%`) |
| **Biological Zeros (`Insulin` / `SkinThickness`)** | `48.70%` / `29.56%` | `~48.7%` / `~29.6%` | `48.64%` / `29.55%` |
| **Duplicates** | `0` | `0` | `0` exact, `0` feature-only |
| **Provenance / Overlap** | Original UCI PIMA cohort | Includes all `768` PIMA rows | **Cumulative:** Includes all `10,768` V1 rows and all `768` PIMA rows verbatim + `35,000` synthetic/augmented rows |

> **Research Condition:** Because V2 embeds all `10,768` V1 rows and `768` PIMA rows verbatim and adds `35,000` synthetic/augmented observations matching V1's exact class/zero distribution, the three experiments are **nested/overlapping**, not independent external hospital cohorts. Higher metrics on V2 do not establish independent clinical generalization.

---

## 2. Model Performance Comparison

| Metric | Original (`768`) — **Random Forest** | Combined V1 (`10,768`) — **Tuned Stacking** | Combined V2 (`45,768`) — **Stacking (Tuned)** |
|---|---:|---:|---:|
| **Held-Out Test Rows** | `154` | `2,154` | `9,154` |
| **Test Accuracy** | `0.7727` | `0.8018` | `0.9481` |
| **Test Precision** | `0.7021` | `0.7543` | `0.9296` |
| **Test Recall** | `0.6111` | `0.6410` | `0.9211` |
| **Test F1-Score** | `0.6535` | `0.6930` | `0.9253` |
| **Test ROC-AUC** | `0.8181` | `0.8653` | `0.9889` |
| **Test PR-AUC** | `0.6989` | `0.7957` | `0.9817` |
| **Test Brier Score** | `0.1632` | `0.1386` | `0.0372` |

---

## 3. Combined V2 Candidate Summary (`9,154` Held-Out Test Rows)
- **Stacking (Tuned):** CV Acc `0.9425 ± 0.0011`, CV F1 `0.9168 ± 0.0020`, CV ROC-AUC `0.9865 ± 0.0005` (Selected Final Model).
- **Random Forest (Tuned):** CV Acc `0.9421 ± 0.0013`, CV F1 `0.9156 ± 0.0018`, CV ROC-AUC `0.9849 ± 0.0006` (Test F1 `0.9246`, Test AUC `0.9876`).
- **Soft Voting (Tuned):** CV Acc `0.9261 ± 0.0014`, CV F1 `0.8903 ± 0.0022`, CV ROC-AUC `0.9712 ± 0.0011` (Test F1 `0.9013`, Test AUC `0.9761`).
