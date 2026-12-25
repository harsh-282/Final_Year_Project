"""
Steps 4 & 5: Reusable Preprocessing Pipeline & 80/20 Stratified Split
for Diabetes Combined Dataset (Version 1).

Fits ColumnTransformer (SimpleImputer(strategy='median') + StandardScaler())
strictly on X_train (8,614 rows), verifies zero train-test overlap, zero
NaNs/Infs after transform, and saves `diabetes_preprocessor.joblib`,
`reports/preprocessing_report.json`, and `experiment_config.json`.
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
from sklearn.preprocessing import StandardScaler

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from preprocessing.handle_missing_values import (  # noqa: E402
    COMBINED_CSV,
    FEATURE_ORDER,
    REPORTS_DIR,
    TARGET_COL,
    ZERO_AS_MISSING_COLS,
    replace_unrecorded_zeros,
)

SAVED_MODELS_DIR = EXP_DIR / "saved_models"


def load_and_split_combined(csv_path: Path = COMBINED_CSV):
    """Load combined CSV read-only, mark unrecorded zeros as NaN, and split 80/20 stratified."""
    df = pd.read_csv(csv_path)
    X = replace_unrecorded_zeros(df[FEATURE_ORDER].copy())
    y = df[TARGET_COL].astype(int).copy()
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


def build_preprocessing_pipeline(feature_names: list[str] = FEATURE_ORDER) -> ColumnTransformer:
    """Build reusable median-imputation + StandardScaler ColumnTransformer."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("num", num_pipe, list(feature_names))],
        remainder="drop",
    )


def run_preprocessing() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    orig_stat = (COMBINED_CSV.stat().st_size, COMBINED_CSV.stat().st_mtime)

    X_train, X_test, y_train, y_test = load_and_split_combined()
    index_overlap = len(set(X_train.index).intersection(set(X_test.index)))
    assert index_overlap == 0, f"Train-test index overlap detected: {index_overlap}"

    preprocessor = build_preprocessing_pipeline(FEATURE_ORDER)
    preprocessor.fit(X_train)

    X_train_proc = preprocessor.transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    train_nans = int(np.isnan(X_train_proc).sum())
    test_nans = int(np.isnan(X_test_proc).sum())
    train_infs = int(np.isinf(X_train_proc).sum())
    test_infs = int(np.isinf(X_test_proc).sum())
    assert train_nans == 0 and test_nans == 0
    assert train_infs == 0 and test_infs == 0

    preproc_path = SAVED_MODELS_DIR / "diabetes_preprocessor.joblib"
    joblib.dump(preprocessor, preproc_path)

    split_info = {
        "test_size": 0.20,
        "random_state": 42,
        "stratified": True,
        "x_train_shape": list(X_train.shape),
        "x_test_shape": list(X_test.shape),
        "y_train_shape": list(y_train.shape),
        "y_test_shape": list(y_test.shape),
        "train_test_index_overlap": index_overlap,
        "train_class_distribution": {
            "0": int((y_train == 0).sum()),
            "1": int((y_train == 1).sum()),
            "positive_pct": round(float((y_train == 1).mean() * 100), 2),
        },
        "test_class_distribution": {
            "0": int((y_test == 0).sum()),
            "1": int((y_test == 1).sum()),
            "positive_pct": round(float((y_test == 1).mean() * 100), 2),
        },
    }

    with open(REPORTS_DIR / "preprocessing_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "feature_order": FEATURE_ORDER,
                "zero_as_missing_columns": ZERO_AS_MISSING_COLS,
                "imputation_strategy": "SimpleImputer(strategy='median')",
                "scaling_strategy": "StandardScaler()",
                "split": split_info,
                "post_transform_checks": {
                    "train_nans": train_nans,
                    "test_nans": test_nans,
                    "train_infs": train_infs,
                    "test_infs": test_infs,
                },
                "saved_preprocessor": str(preproc_path.relative_to(EXP_DIR)),
            },
            f,
            indent=2,
        )

    with open(EXP_DIR / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment_name": "combined_v1_10768",
                "dataset": COMBINED_CSV.name,
                "feature_order": FEATURE_ORDER,
                "target_column": TARGET_COL,
                "random_state": 42,
                "test_size": 0.20,
                "cv_folds": 5,
            },
            f,
            indent=2,
        )

    unchanged = (COMBINED_CSV.stat().st_size, COMBINED_CSV.stat().st_mtime) == orig_stat
    print("=" * 84)
    print("COMBINED DIABETES V1 - STEPS 4 & 5: PREPROCESSING & STRATIFIED SPLIT")
    print("=" * 84)
    print(f"X_train: {X_train.shape} | X_test: {X_test.shape} | Index overlap: {index_overlap}")
    print(f"Train classes: 0={split_info['train_class_distribution']['0']}, 1={split_info['train_class_distribution']['1']} ({split_info['train_class_distribution']['positive_pct']}%)")
    print(f"Test classes : 0={split_info['test_class_distribution']['0']}, 1={split_info['test_class_distribution']['1']} ({split_info['test_class_distribution']['positive_pct']}%)")
    print(f"Post-transform NaNs/Infs: {train_nans}/{test_nans} NaNs, {train_infs}/{test_infs} Infs")
    print(f"Saved preprocessor: {preproc_path}")
    print(f"CSV unchanged: {unchanged}")
    print("=" * 84)


if __name__ == "__main__":
    run_preprocessing()
