"""
Steps 4 & 5: Reusable Feature Preprocessing Pipeline & Train-Test Split for CKD.

Excludes `id` and `classification` from predictors (24 clinical features total).
- Continuous numeric (11): age, bp, bgr, bu, sc, sod, pot, hemo, pcv, wc, rc
  -> SimpleImputer(strategy="median") + StandardScaler()
- Ordinal numeric (3): sg, al, su
  -> SimpleImputer(strategy="median") + StandardScaler()
- Categorical (10): rbc, pc, pcc, ba, htn, dm, cad, appet, pe, ane
  -> SimpleImputer(strategy="most_frequent") + OneHotEncoder(handle_unknown="ignore")

Stratified 80:20 split with random_state=42 (ckd=1, notckd=0).
"""

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CKD_DIR = Path(__file__).resolve().parents[1]
if str(CKD_DIR) not in sys.path:
    sys.path.insert(0, str(CKD_DIR))

from preprocessing.handle_missing_values import (  # noqa: E402
    CATEGORICAL_FEATURES,
    CONTINUOUS_NUMERIC_FEATURES,
    ID_COLUMN,
    ORDINAL_NUMERIC_FEATURES,
    TARGET_COLUMN,
    clean_ckd_dataframe,
)

DATASET_PATH = CKD_DIR / "dataset" / "kidney_disease.csv"
SAVED_MODELS_DIR = CKD_DIR / "saved_models"
EVAL_DIR = CKD_DIR / "evaluation"

NUMERIC_FEATURES = CONTINUOUS_NUMERIC_FEATURES + ORDINAL_NUMERIC_FEATURES
ALL_FEATURES = [
    "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba",
    "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc",
    "htn", "dm", "cad", "appet", "pe", "ane",
]
TARGET_MAPPING = {"notckd": 0, "ckd": 1}


def load_and_split_data(csv_path: Path = DATASET_PATH):
    """Load CKD CSV read-only, clean strings/numerics/target, and split 80/20 stratified."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    raw_df = pd.read_csv(csv_path)
    cleaned_df, _ = clean_ckd_dataframe(raw_df)

    X = cleaned_df[ALL_FEATURES].copy()
    y = cleaned_df[TARGET_COLUMN].map(TARGET_MAPPING).astype(int).copy()

    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


def build_preprocessing_pipeline() -> ColumnTransformer:
    """Build reusable ColumnTransformer using pure Scikit-learn components."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return clean feature names after OneHotEncoding for SHAP/LIME."""
    return [n.split("__", 1)[-1] for n in preprocessor.get_feature_names_out()]


def run_preprocessing() -> None:
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    orig_stat = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime)

    X_train, X_test, y_train, y_test = load_and_split_data(DATASET_PATH)
    preprocessor = build_preprocessing_pipeline()
    preprocessor.fit(X_train)

    X_train_proc = preprocessor.transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    transformed_names = get_transformed_feature_names(preprocessor)

    preproc_path = SAVED_MODELS_DIR / "ckd_preprocessor.joblib"
    joblib.dump(preprocessor, preproc_path)

    config_path = EVAL_DIR / "ckd_preprocessing_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": DATASET_PATH.name,
                "excluded_columns": [ID_COLUMN, TARGET_COLUMN],
                "target_column": TARGET_COLUMN,
                "target_mapping": TARGET_MAPPING,
                "expected_input_feature_order": ALL_FEATURES,
                "continuous_numeric_features": CONTINUOUS_NUMERIC_FEATURES,
                "ordinal_numeric_features": ORDINAL_NUMERIC_FEATURES,
                "categorical_features": CATEGORICAL_FEATURES,
                "transformed_feature_count": len(transformed_names),
                "transformed_feature_names": transformed_names,
                "split": {
                    "test_size": 0.20,
                    "random_state": 42,
                    "stratified": True,
                    "train_samples": int(len(X_train)),
                    "test_samples": int(len(X_test)),
                    "train_class_counts": {"0_notckd": int((y_train == 0).sum()), "1_ckd": int((y_train == 1).sum())},
                    "test_class_counts": {"0_notckd": int((y_test == 0).sum()), "1_ckd": int((y_test == 1).sum())},
                },
            },
            f,
            indent=2,
        )

    unchanged = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime) == orig_stat
    print("=" * 84)
    print("CKD - STEPS 4 & 5: PREPROCESSING & STRATIFIED SPLIT")
    print("=" * 84)
    print(f"X_train raw shape       : {X_train.shape} | processed shape: {X_train_proc.shape}")
    print(f"X_test raw shape        : {X_test.shape} | processed shape: {X_test_proc.shape}")
    print(f"Train class counts      : notckd(0)={int((y_train == 0).sum())}, ckd(1)={int((y_train == 1).sum())}")
    print(f"Test class counts       : notckd(0)={int((y_test == 0).sum())}, ckd(1)={int((y_test == 1).sum())}")
    print(f"NaNs after transform    : train={int(np.isnan(X_train_proc).sum())}, test={int(np.isnan(X_test_proc).sum())}")
    print(f"Transformed features ({len(transformed_names)}): {transformed_names}")
    print(f"Saved preprocessor      : {preproc_path}")
    print(f"Saved config JSON       : {config_path}")
    print(f"Original CSV unchanged  : {unchanged}")
    print("=" * 84)


if __name__ == "__main__":
    try:
        run_preprocessing()
    except Exception as exc:
        print(f"[ERROR] CKD preprocessing failed: {exc}", file=sys.stderr)
        sys.exit(1)
