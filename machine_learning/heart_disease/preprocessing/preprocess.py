"""
Steps 4 & 5: Reusable Feature Preprocessing Pipeline & Train-Test Split
for the Heart Disease (Cleveland) dataset.

Feature groups:
- Continuous/discrete numeric (5): age, trestbps, chol, thalach, oldpeak
  -> SimpleImputer(strategy="median") + StandardScaler()
- Binary / ordinal numeric codes (4): sex, fbs, exang, ca
  -> SimpleImputer(strategy="most_frequent") + StandardScaler()
- Nominal categorical codes (4): cp, restecg, slope, thal
  -> SimpleImputer(strategy="most_frequent") + OneHotEncoder(handle_unknown="ignore")

Valid zero values are preserved (NOT converted to NaN).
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

HEART_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = HEART_DIR / "dataset" / "heart_disease_cleveland.csv"
SAVED_MODELS_DIR = HEART_DIR / "saved_models"
EVAL_DIR = HEART_DIR / "evaluation"

TARGET_COLUMN = "target"
NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
ORDINAL_BINARY_FEATURES = ["sex", "fbs", "exang", "ca"]
NOMINAL_FEATURES = ["cp", "restecg", "slope", "thal"]
ALL_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]


def load_and_split_data(csv_path: Path = DATASET_PATH):
    """Load Heart Disease CSV read-only and perform stratified 80/20 split (random_state=42)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    return train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )


def build_preprocessing_pipeline() -> ColumnTransformer:
    """Build reusable ColumnTransformer preserving ordinal/binary info and one-hot encoding nominals."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ordinal_binary_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("scaler", StandardScaler()),
        ]
    )
    nominal_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_FEATURES),
            ("ord_bin", ordinal_binary_pipe, ORDINAL_BINARY_FEATURES),
            ("nom", nominal_pipe, NOMINAL_FEATURES),
        ],
        remainder="drop",
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract clean transformed feature names for SHAP/LIME explainability."""
    raw_names = list(preprocessor.get_feature_names_out())
    cleaned = []
    for name in raw_names:
        cleaned.append(name.split("__", 1)[-1])
    return cleaned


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

    preproc_path = SAVED_MODELS_DIR / "heart_preprocessor.joblib"
    joblib.dump(preprocessor, preproc_path)

    config_path = EVAL_DIR / "heart_preprocessing_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": DATASET_PATH.name,
                "target_column": TARGET_COLUMN,
                "original_feature_order": ALL_FEATURES,
                "numeric_features": NUMERIC_FEATURES,
                "ordinal_binary_features": ORDINAL_BINARY_FEATURES,
                "nominal_features": NOMINAL_FEATURES,
                "transformed_feature_count": len(transformed_names),
                "transformed_feature_names": transformed_names,
                "split": {
                    "test_size": 0.20,
                    "random_state": 42,
                    "stratified": True,
                    "train_samples": int(len(X_train)),
                    "test_samples": int(len(X_test)),
                    "train_class_counts": {"0": int((y_train == 0).sum()), "1": int((y_train == 1).sum())},
                    "test_class_counts": {"0": int((y_test == 0).sum()), "1": int((y_test == 1).sum())},
                },
            },
            f,
            indent=2,
        )

    unchanged = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime) == orig_stat
    print("=" * 80)
    print("HEART DISEASE - STEPS 4 & 5: PREPROCESSING & STRATIFIED SPLIT")
    print("=" * 80)
    print(f"X_train raw shape       : {X_train.shape} | processed shape: {X_train_proc.shape}")
    print(f"X_test raw shape        : {X_test.shape} | processed shape: {X_test_proc.shape}")
    print(f"Train class counts      : 0={int((y_train == 0).sum())}, 1={int((y_train == 1).sum())}")
    print(f"Test class counts       : 0={int((y_test == 0).sum())}, 1={int((y_test == 1).sum())}")
    print(f"NaNs after transform    : train={int(np.isnan(X_train_proc).sum())}, test={int(np.isnan(X_test_proc).sum())}")
    print(f"Transformed features ({len(transformed_names)}): {transformed_names}")
    print(f"Saved preprocessor      : {preproc_path}")
    print(f"Saved config JSON       : {config_path}")
    print(f"Original CSV unchanged  : {unchanged}")
    print("=" * 80)


if __name__ == "__main__":
    try:
        run_preprocessing()
    except Exception as exc:
        print(f"[ERROR] Preprocessing failed: {exc}", file=sys.stderr)
        sys.exit(1)
