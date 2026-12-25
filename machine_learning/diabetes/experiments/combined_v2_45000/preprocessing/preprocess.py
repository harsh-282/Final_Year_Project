"""
Step 4 & 5: Reproducible Leakage-Free Preprocessing Pipeline & Stratified Split
for Diabetes Combined V2 (45,768 records).
"""

import sys
from pathlib import Path
import joblib
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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


def build_preprocessor(strategy: str = "median") -> Pipeline:
    """Build leakage-free numerical preprocessing pipeline."""
    return Pipeline([
        ("imputer", SimpleImputer(strategy=strategy)),
        ("scaler", StandardScaler()),
    ])


def run_preprocessing() -> dict:
    ensure_dirs()
    cfg = load_config()
    X_train, X_test, y_train, y_test = get_train_test_split()

    overlap = len(set(X_train.index).intersection(set(X_test.index)))
    assert overlap == 0, f"Train-test index overlap: {overlap}"

    preprocessor = build_preprocessor("median")
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    assert not np.isnan(X_train_t).any(), "NaNs remain in X_train"
    assert not np.isnan(X_test_t).any(), "NaNs remain in X_test"
    assert not np.isinf(X_train_t).any(), "Infs remain in X_train"
    assert not np.isinf(X_test_t).any(), "Infs remain in X_test"

    prep_path = SAVED_MODELS_DIR / "diabetes_v2_preprocessor.joblib"
    joblib.dump(preprocessor, safe_path(prep_path))

    report = {
        "train_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
        "test_shape": [int(X_test.shape[0]), int(X_test.shape[1])],
        "feature_order": cfg["feature_order"],
        "train_class_distribution": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test_class_distribution": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        "train_test_index_overlap": overlap,
        "nan_after_transform": 0,
        "inf_after_transform": 0,
        "preprocessor_saved_path": "machine_learning/diabetes/experiments/combined_v2_45000/saved_models/diabetes_v2_preprocessor.joblib",
    }
    save_json(REPORTS_DIR / "preprocessing_report.json", report)
    print(f"Step 4-5 Preprocessing complete. X_train={X_train.shape}, X_test={X_test.shape}")
    return report


if __name__ == "__main__":
    run_preprocessing()
