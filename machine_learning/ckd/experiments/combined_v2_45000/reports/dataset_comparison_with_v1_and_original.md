# Dataset & Experiment Comparison: Original UCI CKD (400) vs. Combined V1 (10,400) vs. Combined V2 (45,400)

**Project:** An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction

---

## 1. Dataset & Provenance Comparison

| Attribute | Original UCI CKD (`400`) | Combined V1 (`10,400`) | Combined V2 (`45,400`) |
|---|---|---|---|
| **Dataset File** | `kidney_disease.csv` | `kidney_disease_dataset_10400.csv` | `kidney_disease_dataset_45400.csv` |
| **Dimensions** | `400 × 26` (`id` + `24` features + `classification`) | `10,400 × 25` (`id` excluded) | `45,400 × 25` (`id` excluded) |
| **Target Distribution** | `ckd`: `250` (`62.5%`), `notckd`: `150` (`37.5%`) | `ckd`: `6,500` (`62.5%`), `notckd`: `3,900` (`37.5%`) | `ckd`: `28,375` (`62.5%`), `notckd`: `17,025` (`37.5%`) |
| **Top Missing Features** | `rbc` (`38.0%`), `rc` (`32.75%`), `wc` (`26.5%`) | `rbc` (`37.49%`), `rc` (`33.45%`), `wc` (`26.18%`) | `rbc` (`37.65%`), `rc` (`32.42%`), `wc` (`25.96%`) |
| **Duplicates** | `0` | `0` exact, `0` feature-only | `0` exact, `0` feature-only |
| **Provenance / Overlap** | Original UCI CKD cohort | Includes all `400` original rows verbatim | **Cumulative:** Includes all `10,400` V1 rows and all `400` original rows verbatim + `35,000` synthetic/augmented rows |

> **Research Condition:** Because V2 embeds all `10,400` V1 rows and all `400` original UCI CKD rows verbatim and adds `35,000` synthetic/augmented records preserving V1's exact class and missingness rates, the three experiments are **nested/overlapping**, not independent hospital cohorts. Near-perfect metrics on V2 reflect strong clinical separability plus synthetic/augmented data alignment, not independent clinical generalisation.

---

## 2. Model Performance Comparison

| Metric | Original (`400`) — **Soft Voting (Tuned)** | Combined V1 (`10,400`) — **Random Forest (Tuned)** | Combined V2 (`45,400`) — **Random Forest (Tuned)** |
|---|---:|---:|---:|
| **Held-Out Test Rows** | `80` | `2,080` | `9,080` |
| **CV ROC-AUC** | `1.0000` | `1.0000` | `1.0000` |
| **Test Accuracy** | `1.0000` | `0.9981` | `0.9998` |
| **Test Precision** | `1.0000` | `0.9992` | `0.9998` |
| **Test Recall** | `1.0000` | `0.9977` | `0.9998` |
| **Test F1-Score** | `1.0000` | `0.9985` | `0.9998` |
| **Test ROC-AUC** | `1.0000` | `1.0000` | `1.0000` |
| **Test PR-AUC** | `1.0000` | `1.0000` | `1.0000` |
| **Test Brier Score** | `0.0065` | `0.0018` | `0.0003` |

---

## 3. Combined V2 Candidate Summary (`9,080` Held-Out Test Rows)
- **Random Forest (Tuned):** CV Acc `0.9998 ± 0.0001`, CV F1 `0.9998 ± 0.0001`, CV ROC-AUC `1.0000 ± 0.0000` (Selected Final Model).
- **Soft Voting (Tuned):** CV Acc `0.9997 ± 0.0002`, CV F1 `0.9998 ± 0.0002`, CV ROC-AUC `1.0000`, Test F1 `0.9999`, Brier `0.0002`.
- **Stacking (Tuned):** CV Acc `0.9997 ± 0.0002`, CV F1 `0.9998 ± 0.0002`, CV ROC-AUC `1.0000`, Test F1 `0.9999`, Brier `0.0001`.
