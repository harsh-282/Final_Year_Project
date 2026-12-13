# Imputation Comparison Report — Median vs. KNN (`k=5`, Distance-Weighted)

**Script:** `machine_learning/diabetes/preprocessing/imputation_comparison.py`  
**Outputs:** `evaluation/imputation_comparison.csv`, `evaluation/imputation_comparison.json`

---

## 1. Experiment Setup
- Both strategies used the exact same `80/20` stratified split (`random_state=42`) with `0` converted to `NaN` in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`.
- **Median Pipeline:** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **KNN Pipeline:** `StandardScaler()` → `KNNImputer(n_neighbors=5, weights="distance")` → `StandardScaler()` *(pre-scaled so Euclidean distance is not dominated by high-variance columns like `Insulin`)*
- All imputation and scaling steps were fit strictly inside training folds (zero data leakage).

---

## 2. Observed Results

| Imputation | Model | CV Acc | CV F1 | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Median** | Random Forest | **0.7639** | **0.6330** | 0.8154 | **0.7727** | **0.7021** | **0.6111** | **0.6535** | **0.8181** | **0.6989** | **0.1632** |
| KNN (k=5) | Random Forest | 0.7573 | 0.6299 | **0.8195** | 0.7208 | 0.6122 | 0.5556 | 0.5825 | 0.8023 | 0.6553 | 0.1715 |
| **Median** | Soft Voting | **0.7752** | **0.6463** | 0.8292 | **0.7727** | **0.7111** | **0.5926** | **0.6465** | **0.8220** | **0.6820** | **0.1663** |
| KNN (k=5) | Soft Voting | 0.7687 | 0.6366 | **0.8348** | 0.7468 | 0.6667 | 0.5556 | 0.6061 | 0.8163 | 0.6705 | 0.1706 |
| **Median** | Stacking | **0.7833** | **0.6535** | 0.8404 | 0.7078 | 0.6000 | 0.5000 | 0.5455 | **0.8148** | **0.6891** | **0.1742** |
| KNN (k=5) | Stacking | 0.7752 | 0.6392 | **0.8432** | 0.7078 | 0.6000 | 0.5000 | 0.5455 | 0.8131 | 0.6807 | 0.1761 |

---

## 3. Decision
**Retain Median Imputation.**  
Although KNN imputation slightly increased training CV ROC-AUC (`+0.0028` to `+0.0056`), it **decreased CV Accuracy, CV F1, and every held-out test metric across Random Forest and Soft Voting** (e.g., Random Forest Test F1 dropped from `0.6535` to `0.5825`). The existing `preprocessing/preprocess.py` pipeline remains unchanged.
