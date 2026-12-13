# Heart Disease — Preprocessing & Split Report (Steps 3–5)

**Scripts:** `preprocessing/handle_missing_values.py`, `preprocessing/preprocess.py`  
**Artifacts:** `saved_models/heart_preprocessor.joblib`, `evaluation/heart_preprocessing_config.json`

## 1. Missing Values & Train-Only Imputation
- `ca`: `4` missing (`1.32%`) — `1` in train, `3` in test → imputed with training-set mode (`0.0`).
- `thal`: `2` missing (`0.66%`) — `1` in train, `1` in test → imputed with training-set mode (`3.0`).
- Zero missing values remain in both train and test after transformation.

## 2. Feature Pipeline (`ColumnTransformer`)
- **Numeric (`5`):** `age`, `trestbps`, `chol`, `thalach`, `oldpeak` → `SimpleImputer(strategy="median")` + `StandardScaler()`.
- **Binary/Ordinal (`4`):** `sex`, `fbs`, `exang`, `ca` → `SimpleImputer(strategy="most_frequent")` + `StandardScaler()`.
- **Nominal (`4`):** `cp`, `restecg`, `slope`, `thal` → `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`.
- **Total Transformed Features:** `22` (`5 + 4 + 13` one-hot columns).

## 3. Stratified 80/20 Train-Test Split (`random_state=42`)
- **Training Set:** `242` samples (`0 = 131`, `1 = 111`)
- **Held-Out Test Set:** `61` samples (`0 = 33`, `1 = 28`)
- Original CSV unchanged; preprocessing fit strictly on training data / inside CV folds.
