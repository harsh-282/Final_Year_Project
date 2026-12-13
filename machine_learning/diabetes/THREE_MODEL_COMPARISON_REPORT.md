# Three-Model Comparison Report — Diabetes Module

**Script:** `machine_learning/diabetes/evaluation/compare_three_models.py`  
**Outputs:** `three_model_comparison.csv`, `three_model_comparison.json`, `three_model_roc_curve.png`, `three_model_precision_recall_curve.png`, `three_model_confusion_matrices.png`, `stacking_confusion_matrix.png`

---

## 1. Fair Comparison Table (Identical 80/20 Stratified Split, `random_state=42`)

| Model | CV Acc | CV F1 (Mean ± Std) | CV ROC-AUC | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC | Test PR-AUC | Test Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | 0.7639 | 0.6330 ± 0.0192 | 0.8154 | **0.7727** | 0.7021 | **0.6111** | **0.6535** | 0.8181 | **0.6989** | **0.1632** |
| **Soft Voting Ensemble** | 0.7752 | 0.6463 ± 0.0219 | 0.8292 | **0.7727** | **0.7111** | 0.5926 | 0.6465 | **0.8220** | 0.6820 | 0.1663 |
| **Stacking Ensemble** | **0.7833** | **0.6535 ± 0.0174** | **0.8404** | 0.7078 | 0.6000 | 0.5000 | 0.5455 | 0.8148 | 0.6891 | 0.1742 |

---

## 2. Strengths & Weaknesses

### Random Forest
- **Strengths:** Best held-out test **F1 (`0.6535`)**, **Recall (`0.6111`)**, **PR-AUC (`0.6989`)**, and **Brier score (`0.1632`)**; tied for best Test Accuracy (`0.7727`). Fast, exact `TreeExplainer` SHAP support.
- **Weaknesses:** Lower training CV ROC-AUC (`0.8154`) and CV F1 (`0.6330`) than both ensembles.

### Soft Voting Ensemble (`LR + RF + SVM + XGBoost`)
- **Strengths:** Highest held-out **Test ROC-AUC (`0.8220`)** and **Test Precision (`0.7111`)**; tied Test Accuracy (`0.7727`); stronger CV metrics than Random Forest.
- **Weaknesses:** Slightly lower Test Recall (`0.5926`, 1 fewer TP), Test F1 (`0.6465`), PR-AUC (`0.6820`), and Brier score (`0.1663`); requires slower model-agnostic `KernelExplainer` for SHAP.

### Stacking Ensemble (`LR + RF + SVM + XGBoost -> Meta LR`)
- **Strengths:** Highest **training 5-fold CV Accuracy (`0.7833`)**, **CV F1 (`0.6535 ± 0.0174`)**, and **CV ROC-AUC (`0.8404`)**.
- **Weaknesses:** Weakest held-out test performance across **Accuracy (`0.7078`)**, **Precision (`0.6000`)**, **Recall (`0.5000`)**, **F1 (`0.5455`)**, **ROC-AUC (`0.8148`)**, and **Brier score (`0.1742`)**, missing 27 of 54 positive cases on the test split.
