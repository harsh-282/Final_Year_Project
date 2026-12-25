"""
Step 10C: Save Complete Metadata for Heart Disease Combined V2 Final Model.
"""

from datetime import datetime, timezone
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
import shap

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import REPORTS_DIR, SAVED_MODELS_DIR, XAI_DIR, load_config, safe_path, save_json


def save_metadata() -> dict:
    cfg = load_config()
    with open(safe_path(REPORTS_DIR / "eda_report.json"), "r", encoding="utf-8") as f:
        eda_rep = json.load(f)
    with open(safe_path(REPORTS_DIR / "preprocessing_report.json"), "r", encoding="utf-8") as f:
        prep_rep = json.load(f)
    with open(safe_path(REPORTS_DIR / "final_evaluation_report.json"), "r", encoding="utf-8") as f:
        eval_rep = json.load(f)
    with open(safe_path(XAI_DIR / "shap_results.json"), "r", encoding="utf-8") as f:
        shap_rep = json.load(f)

    model = joblib.load(safe_path(SAVED_MODELS_DIR / "heart_v2_final_model.joblib"))

    metadata = {
        "project_title": "An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction",
        "disease_name": "Heart Disease",
        "experiment_name": cfg["experiment_name"],
        "dataset_name": "heart_disease_dataset_45303.csv",
        "dataset_record_count": eda_rep["shape"]["rows"],
        "input_feature_names": cfg["feature_order"],
        "target_column": cfg["target_column"],
        "target_encoding": cfg["target_mapping"],
        "selected_model_name": eval_rep["selected_final_model"],
        "model_parameters": str(model.named_steps["clf"]),
        "preprocessing": {
            "transformed_feature_count": prep_rep["transformed_feature_count"],
            "imputation_strategy": {
                "numerical": "SimpleImputer(strategy='median')",
                "categorical": "SimpleImputer(strategy='most_frequent')",
            },
            "encoding_strategy": "OneHotEncoder(handle_unknown='ignore', sparse_output=False) on nominal features; StandardScaler() on numeric & ordinal/binary features",
            "scaling_strategy": "StandardScaler()",
        },
        "train_test_split": {
            "train_rows": prep_rep["train_shape"][0],
            "test_rows": prep_rep["test_shape"][0],
            "stratify": True,
            "random_state": cfg["split"]["random_state"],
        },
        "selected_metrics": eval_rep["selected_metrics"],
        "top_shap_features": shap_rep["global_feature_importance"][:5],
        "xai_methods": [shap_rep["explainer_type"], "LIME (LimeTabularExplainer)"],
        "model_creation_date_utc": datetime.now(timezone.utc).isoformat(),
        "library_versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "shap": shap.__version__,
            "joblib": joblib.__version__,
        },
        "flask_connected": False,
        "disclaimer": "Academic research prototype only. Not medically validated.",
    }
    save_json(SAVED_MODELS_DIR / "heart_v2_model_metadata.json", metadata)
    print("Saved heart_v2_model_metadata.json successfully.")
    return metadata


if __name__ == "__main__":
    save_metadata()
