"""
Step 10 (Part B): Save final Combined Diabetes V1 model & metadata.
Does NOT touch `machine_learning/diabetes/saved_models/diabetes_final_model.joblib`.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import joblib

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from preprocessing.handle_missing_values import FEATURE_ORDER, REPORTS_DIR, TARGET_COL  # noqa: E402

SAVED_DIR = EXP_DIR / "saved_models"


def save_final_model() -> None:
    with open(REPORTS_DIR / "final_evaluation_report.json", "r", encoding="utf-8") as f:
        eval_rep = json.load(f)

    selected_name = eval_rep["selected_final_model"]
    model_info = eval_rep["models"][selected_name]

    pipeline = joblib.load(SAVED_DIR / "selected_final.joblib")
    final_path = SAVED_DIR / "diabetes_final_model.joblib"
    joblib.dump(pipeline, final_path)

    metadata = {
        "experiment_name": "Diabetes Combined Dataset Experiment — Version 1",
        "dataset_name": "diabetes_dataset_10768.csv",
        "dataset_version": "combined_v1_10768",
        "dataset_dimensions": {"rows": 10768, "columns": 9, "input_features": 8},
        "target_column": TARGET_COL,
        "target_mapping": {"0": "No Diabetes", "1": "Diabetes"},
        "feature_names": FEATURE_ORDER,
        "exact_feature_order": FEATURE_ORDER,
        "preprocessing_details": {
            "zero_as_missing_columns": ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"],
            "imputation": "SimpleImputer(strategy='median') (fit on train only)",
            "scaling": "StandardScaler() (fit on train only)",
            "preprocessor_file": "saved_models/diabetes_preprocessor.joblib",
        },
        "selected_algorithm": selected_name,
        "model_parameters": {
            "base_estimators": ["LogisticRegression(C=0.05)", "RandomForest(n=250, max_depth=10, min_samples_split=5)", "SVC(C=0.5, kernel='rbf')", "XGBoost(n=100, max_depth=4, lr=0.05, subsample=0.8)"],
            "meta_learner": "LogisticRegression(max_iter=1000, random_state=42)",
            "stack_method": "predict_proba",
        },
        "training_configuration": {
            "split": "80/20 stratified",
            "random_state": 42,
            "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        },
        "evaluation_metrics": model_info["metrics"],
        "confusion_matrix": model_info["confusion_matrix"],
        "explainability": {
            "shap": "explainability/shap_results.json",
            "lime": "explainability/lime_results.json",
            "plots": "explainability/plots/",
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "disclaimer": "Academic research prototype only. Not medically validated.",
    }
    meta_path = SAVED_DIR / "diabetes_model_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("=" * 80)
    print(f"Saved final model    : {final_path}")
    print(f"Saved final metadata : {meta_path}")
    print("=" * 80)


if __name__ == "__main__":
    save_final_model()
