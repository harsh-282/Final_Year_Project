# CKD — Data Cleaning & Missing-Value Report (Step 3)

**Script:** `preprocessing/handle_missing_values.py`  
**JSON Report:** `evaluation/ckd_cleaning_report.json`

## 1. String & Target Cleaning
- Normalized whitespace/tabs and lowercase across `rbc`, `pc`, `pcc`, `ba`, `pcv`, `wc`, `rc`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane`, and `classification`; converted `?` and empty strings to `NaN`.
- Safely cast `pcv`, `wc`, and `rc` to `float64` (invalid tokens like `\t?` became `NaN`).
- **Target (`classification`):** `{'ckd': 248, 'notckd': 150, 'ckd\t': 2}` → `{'ckd': 250, 'notckd': 150}` (`0` rows dropped).
- **`dm` & `cad`:** Cleaned to `['no', 'yes']`.

## 2. Missing Values After Cleaning (Top Features)
- `rbc`: `152` (`38.00%`), `rc`: `131` (`32.75%`), `wc`: `106` (`26.50%`), `pot`: `88` (`22.00%`), `sod`: `87` (`21.75%`), `pcv`: `71` (`17.75%`), `pc`: `65` (`16.25%`), `hemo`: `52` (`13.00%`), `su`: `49` (`12.25%`), `sg`: `47` (`11.75%`), `al`: `46` (`11.50%`), `bgr`: `44` (`11.00%`).
- Imputation is fit strictly on training data inside the Scikit-learn `Pipeline` (`SimpleImputer(strategy="median")` for numerical/ordinal, `most_frequent` for categorical).
