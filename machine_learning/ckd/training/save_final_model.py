"""
Step 10 (Part A): Export the final CKD model (`ckd_model.joblib`) and metadata.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import joblib

CKD_DIR = Path(__file__).resolve().parents[1]
if str(CKD_DIR) not in sys.path:
    sys.path.insert(0, str(CKD_DIR))

from preprocessing.handle_missing_values import (  # noqa: E402
    CATEGORICAL_FEATURES,
    CONTINUOUS_NUMERIC_FEATURES,
    NUMERIC_FROM_STRING_COLUMNS,
    ORDINAL_NUMERIC_FEATURES,
    STRING_CLEAN_COLUMNS,
    TARGET_COLUMN,
)
from preprocessing.preprocess import ALL_FEATURES, TARGET_MAPPING  # noqa: E402


def save_final_ckd_model() -> None:
    saved_dir = CKD_DIR / "saved_models"
    eval_path = CKD_DIR / "evaluation" / "ckd_final_evaluation.json"
    selected_path = saved_dir / "ckd_selected_tuned_pipeline.joblib"
    final_model_path = saved_dir / "ckd_model.joblib"
    metadata_path = saved_dir / "ckd_model_metadata.json"

    with open(eval_path, "r", encoding="utf-8") as f:
        eval_report = json.load(f)

    best_name = eval_report["selected_model_by_cv"]
    best_info = eval_report["models"][best_name]

    pipeline = joblib.load(selected_path)
    joblib.dump(pipeline, final_model_path)

    metadata = {
        "project_title": (
            "An AI-Assisted Clinical Decision Support Framework Using Ensemble ML "
            "for Chronic Disease Prediction"
        ),
        "disease_name": "Chronic Kidney Disease (CKD)",
        "dataset_name": "kidney_disease.csv",
        "dataset_dimensions": {"rows": 400, "columns": 26, "clinical_predictors": 24},
        "excluded_columns": ["id", "classification"],
        "target_column": TARGET_COLUMN,
        "target_class_mapping": TARGET_MAPPING,
        "original_feature_names": ALL_FEATURES,
        "expected_input_feature_order": ALL_FEATURES,
        "numerical_features": CONTINUOUS_NUMERIC_FEATURES + ORDINAL_NUMERIC_FEATURES,
        "continuous_numerical_features": CONTINUOUS_NUMERIC_FEATURES,
        "ordinal_numerical_features": ORDINAL_NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "string_cleaning_rules": {
            "columns_cleaned": STRING_CLEAN_COLUMNS,
            "numeric_cast_columns": NUMERIC_FROM_STRING_COLUMNS,
            "normalization": "Strip tabs/spaces, lowercase, convert '?'/empty to NaN",
            "target_cleaning": "ckd\\t -> ckd; exactly 2 valid classes (ckd, notckd)",
        },
        "missing_value_strategy": {
            "zero_handling": "Preserve al=0 and su=0 as valid ordinal absence",
            "numeric_imputation": "SimpleImputer(strategy='median')",
            "categorical_imputation": "SimpleImputer(strategy='most_frequent')",
        },
        "imputation_strategy": {
            "numeric": "SimpleImputer(strategy='median')",
            "categorical": "SimpleImputer(strategy='most_frequent')",
        },
        "encoding_strategy": "OneHotEncoder(handle_unknown='ignore', sparse_output=False) on 10 categorical features",
        "scaling_strategy": "StandardScaler() on 14 numerical/ordinal features",
        "selected_algorithm": best_name,
        "ensemble_type": "Soft Voting (Logistic Regression + Random Forest + SVM + XGBoost)",
        "hyperparameters": best_info["best_params"],
        "cross_validation": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "random_state": 42,
        "final_evaluation_metrics": best_info["metrics"],
        "confusion_matrix": best_info["confusion_matrix"],
        "model_version": "1.0.0",
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "disclaimer": "Academic research prototype only. Not medically validated.",
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=" * 82)
    print("STEP 10: EXPORTED FINAL CKD MODEL & METADATA")
    print("=" * 82)
    print(f"Selected model : {best_name}")
    print(f"Model saved    : {final_model_path}")
    print(f"Metadata saved : {metadata_path}")
    print("=" * 82)


if __name__ == "__main__":
    save_final_ckd_model()
