"""
Step 4 & 5: Reproducible Leakage-Free Preprocessing Pipeline & Stratified Split
for CKD Combined V1 (10,400 records).
"""

import sys
from pathlib import Path
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import (
    REPORTS_DIR,
    SAVED_MODELS_DIR,
    ensure_dirs,
    get_train_test_split,
    load_config,
    safe_path,
    save_json,
)


def build_preprocessor(cfg: dict, num_strategy: str = "median") -> ColumnTransformer:
    """Build ColumnTransformer for 14 numerical/ordinal and 10 categorical CKD features."""
    num_cols = cfg["numerical_features"]
    cat_cols = cfg["categorical_features"]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy=num_strategy)),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def run_preprocessing() -> dict:
    ensure_dirs()
    cfg = load_config()
    X_train, X_test, y_train, y_test = get_train_test_split()

    overlap = len(set(X_train.index).intersection(set(X_test.index)))
    assert overlap == 0, f"Train-test index overlap: {overlap}"

    preprocessor = build_preprocessor(cfg)
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)
    feature_names_out = list(preprocessor.get_feature_names_out())

    assert not np.isnan(X_train_t).any(), "NaNs remain in transformed X_train"
    assert not np.isnan(X_test_t).any(), "NaNs remain in transformed X_test"
    assert not np.isinf(X_train_t).any(), "Infs remain in transformed X_train"
    assert not np.isinf(X_test_t).any(), "Infs remain in transformed X_test"

    prep_path = SAVED_MODELS_DIR / "ckd_preprocessor.joblib"
    joblib.dump(preprocessor, safe_path(prep_path))

    report = {
        "train_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
        "test_shape": [int(X_test.shape[0]), int(X_test.shape[1])],
        "transformed_feature_count": len(feature_names_out),
        "transformed_feature_names": feature_names_out,
        "train_class_distribution": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test_class_distribution": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        "train_test_index_overlap": overlap,
        "nan_after_transform": 0,
        "inf_after_transform": 0,
        "preprocessor_saved_path": "machine_learning/ckd/experiments/combined_v1_10400/saved_models/ckd_preprocessor.joblib",
    }
    save_json(REPORTS_DIR / "preprocessing_report.json", report)
    print(f"Step 4-5 Preprocessing complete. X_train={X_train.shape} -> {X_train_t.shape}, X_test={X_test.shape}")
    return report


if __name__ == "__main__":
    run_preprocessing()
