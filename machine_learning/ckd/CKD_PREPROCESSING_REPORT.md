# CKD — Preprocessing & Split Report (Steps 4–5)

**Script:** `preprocessing/preprocess.py`  
**Artifacts:** `saved_models/ckd_preprocessor.joblib`, `evaluation/ckd_preprocessing_config.json`

- **Predictors (`24`):** Excludes `id` and `classification`.
- **Continuous Numeric (`11`):** `age`, `bp`, `bgr`, `bu`, `sc`, `sod`, `pot`, `hemo`, `pcv`, `wc`, `rc` → `SimpleImputer(strategy="median")` + `StandardScaler()`.
- **Ordinal Numeric (`3`):** `sg`, `al`, `su` → `SimpleImputer(strategy="median")` + `StandardScaler()`.
- **Categorical (`10`):** `rbc`, `pc`, `pcc`, `ba`, `htn`, `dm`, `cad`, `appet`, `pe`, `ane` → `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **Transformed Feature Count:** `34` features (`0` NaNs remaining).
- **Stratified 80/20 Split (`random_state=42`):**
  - Training: `320` samples (`notckd=120`, `ckd=200`)
  - Held-Out Test: `80` samples (`notckd=30`, `ckd=50`)
