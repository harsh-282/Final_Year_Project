"""
Step 10D: Save Complete Metadata for Heart Disease Combined V1 Final Model.
"""

from datetime import datetime, timezone
import json
import sys
from pathlib import Path
import joblib

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import REPORTS_DIR, SAVED_MODELS_DIR, load_config, safe_path, save_json


def save_metadata() -> dict:
    cfg = load_config()
    with open(safe_path(EXP_DIR / "dataset_info.json"), "r", encoding="utf-8") as f:
        ds_info = json.load(f)
    with open(safe_path(REPORTS_DIR / "preprocessing_report.json"), "r", encoding="utf-8") as f:
        prep_rep = json.load(f)
    with open(safe_path(REPORTS_DIR / "final_evaluation_report.json"), "r", encoding="utf-8") as f:
        eval_rep = json.load(f)
    with open(safe_path(EXP_DIR / "explainability" / "shap_results.json"), "r", encoding="utf-8") as f:
        shap_rep = json.load(f)

    model = joblib.load(safe_path(SAVED_MODELS_DIR / "heart_disease_final_model.joblib"))

    metadata = {
        "project_title": "An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction",
        "experiment_name": cfg["experiment_name"],
        "dataset_name": ds_info["dataset_filename"],
        "dataset_version": "combined_v1_10303",
        "dataset_dimensions": {"rows": ds_info["rows"], "columns": ds_info["columns"], "input_features": ds_info["input_features"]},
        "dataset_provenance": ds_info["provenance_notes"],
        "target_column": cfg["target_column"],
        "target_mapping": cfg["target_mapping"],
        "expected_input_feature_order": cfg["feature_order"],
        "transformed_feature_names": prep_rep["transformed_feature_names"],
        "categorical_feature_mappings": cfg["allowed_discrete_values"],
        "preprocessing": {
            "numerical": "SimpleImputer(strategy='median') + StandardScaler()",
            "ordinal_binary": "SimpleImputer(strategy='most_frequent') + StandardScaler()",
            "nominal": "SimpleImputer(strategy='most_frequent') + OneHotEncoder(handle_unknown='ignore')",
        },
        "selected_algorithm": eval_rep["selected_final_model"],
        "model_parameters": str(model.named_steps["clf"]),
        "training_configuration": {"split": cfg["split"], "cv": cfg["cv"]},
        "random_seed": cfg["split"]["random_state"],
        "selected_metrics": eval_rep["selected_metrics"],
        "top_shap_features": shap_rep["global_feature_importance"][:5],
        "xai_methods": ["SHAP (KernelExplainer)", "LIME (LimeTabularExplainer)"],
        "model_creation_date_utc": datetime.now(timezone.utc).isoformat(),
        "flask_connected": False,
        "disclaimer": "Academic research prototype only. Not medically validated.",
    }
    save_json(SAVED_MODELS_DIR / "heart_disease_model_metadata.json", metadata)
    print("Saved heart_disease_model_metadata.json successfully.")
    return metadata


if __name__ == "__main__":
    save_metadata()
