"""
Step 10 (Part A): Export the final Heart Disease model and metadata.

Exports `saved_models/heart_model.joblib` and `saved_models/heart_model_metadata.json`
without retraining or modifying existing dataset/model files.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import joblib

HEART_DIR = Path(__file__).resolve().parents[1]
if str(HEART_DIR) not in sys.path:
    sys.path.insert(0, str(HEART_DIR))

from preprocessing.preprocess import (  # noqa: E402
    ALL_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_BINARY_FEATURES,
    TARGET_COLUMN,
)


def save_final_heart_model() -> None:
    saved_dir = HEART_DIR / "saved_models"
    eval_path = HEART_DIR / "evaluation" / "heart_final_evaluation.json"
    selected_path = saved_dir / "heart_selected_tuned_pipeline.joblib"
    final_model_path = saved_dir / "heart_model.joblib"
    metadata_path = saved_dir / "heart_model_metadata.json"

    with open(eval_path, "r", encoding="utf-8") as f:
        eval_report = json.load(f)

    best_name = eval_report["selected_model_by_cv_roc_auc"]
    best_info = eval_report["models"][best_name]

    pipeline = joblib.load(selected_path)
    joblib.dump(pipeline, final_model_path)

    metadata = {
        "project_title": (
            "An AI-Assisted Clinical Decision Support Framework Using Ensemble ML "
            "for Chronic Disease Prediction"
        ),
        "disease_name": "Heart Disease",
        "dataset_name": "heart_disease_cleveland.csv",
        "dataset_dimensions": {"rows": 303, "columns": 14},
        "target_column": TARGET_COLUMN,
        "target_class_mapping": {"0": "No Heart Disease", "1": "Heart Disease"},
        "original_feature_names": ALL_FEATURES,
        "expected_input_feature_order": ALL_FEATURES,
        "numerical_features": NUMERIC_FEATURES,
        "categorical_features": ORDINAL_BINARY_FEATURES + NOMINAL_FEATURES,
        "ordinal_binary_features": ORDINAL_BINARY_FEATURES,
        "nominal_features": NOMINAL_FEATURES,
        "imputation_strategy": {
            "numeric": "SimpleImputer(strategy='median')",
            "categorical": "SimpleImputer(strategy='most_frequent')",
        },
        "encoding_strategy": {
            "nominal": "OneHotEncoder(handle_unknown='ignore', sparse_output=False)",
            "ordinal_binary": "Preserved as numeric codes",
        },
        "scaling_strategy": "StandardScaler() on numeric and ordinal/binary features",
        "selected_algorithm": best_name,
        "ensemble_type": "None (single regularized linear model selected by Training CV ROC-AUC)",
        "alternative_ensembles_saved": [
            "heart_soft_voting_tuned.joblib",
            "heart_stacking_tuned.joblib",
        ],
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

    print("=" * 80)
    print("STEP 10: EXPORTED FINAL HEART DISEASE MODEL & METADATA")
    print("=" * 80)
    print(f"Selected model : {best_name}")
    print(f"Model saved    : {final_model_path}")
    print(f"Metadata saved : {metadata_path}")
    print("=" * 80)


if __name__ == "__main__":
    save_final_heart_model()
