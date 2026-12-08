"""
Step 10 (Part A): Save the provisional final Diabetes model and metadata.

Loads the already-trained Random Forest pipeline (`random_forest_pipeline.joblib`)
without retraining or modifying existing models or the raw dataset, saves a
verified copy as `diabetes_final_model.joblib`, and writes structured model
metadata to `diabetes_model_metadata.json`.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import joblib

DIABETES_DIR = Path(__file__).resolve().parents[1]
if str(DIABETES_DIR) not in sys.path:
    sys.path.insert(0, str(DIABETES_DIR))

from preprocessing.preprocess import PIMA_COLUMNS, TARGET_COLUMN  # noqa: E402


def get_library_versions() -> dict:
    """Collect exact installed versions of Python and ML libraries."""
    versions = {"python": platform.python_version()}
    for pkg in ("pandas", "numpy", "scikit-learn", "xgboost", "joblib", "shap", "lime"):
        mod_name = "sklearn" if pkg == "scikit-learn" else pkg
        try:
            mod = __import__(mod_name)
            versions[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            versions[pkg] = "not_installed"
    return versions


def save_final_model_and_metadata() -> None:
    """Save verified copy of Random Forest pipeline and write model metadata JSON."""
    saved_models_dir = DIABETES_DIR / "saved_models"
    eval_json_path = DIABETES_DIR / "evaluation" / "final_model_evaluation.json"
    source_model_path = saved_models_dir / "random_forest_pipeline.joblib"
    ensemble_model_path = saved_models_dir / "diabetes_soft_voting_ensemble.joblib"
    final_model_path = saved_models_dir / "diabetes_final_model.joblib"
    metadata_path = saved_models_dir / "diabetes_model_metadata.json"

    if not source_model_path.exists():
        raise FileNotFoundError(
            f"Source model not found: {source_model_path}\n"
            "Run training/train.py first."
        )
    if not eval_json_path.exists():
        raise FileNotFoundError(
            f"Step 8 evaluation report not found: {eval_json_path}\n"
            "Run evaluation/evaluate.py first."
        )

    # Record source model metadata to guarantee existing files remain untouched
    source_stat = (source_model_path.stat().st_size, source_model_path.stat().st_mtime)
    ensemble_stat = (
        (ensemble_model_path.stat().st_size, ensemble_model_path.stat().st_mtime)
        if ensemble_model_path.exists()
        else None
    )

    # Load already-trained Random Forest pipeline (no retraining)
    rf_pipeline = joblib.load(source_model_path)

    # Read Step 8 evaluation metrics directly from saved JSON
    with open(eval_json_path, "r", encoding="utf-8") as f:
        eval_report = json.load(f)

    rf_eval = eval_report["models"]["Random Forest"]
    feature_names = [col for col in PIMA_COLUMNS if col != TARGET_COLUMN]

    # Save verified copy as the provisional final Diabetes model
    joblib.dump(rf_pipeline, final_model_path)

    metadata = {
        "project_name": (
            "An AI-Assisted Clinical Decision Support Framework Using Ensemble ML "
            "for Chronic Disease Prediction"
        ),
        "disease_module": "diabetes",
        "dataset_name": "pima-indians-diabetes.csv",
        "selected_algorithm": "Random Forest (Provisional Final Model)",
        "alternative_model": "Soft Voting Ensemble (diabetes_soft_voting_ensemble.joblib)",
        "model_filename": final_model_path.name,
        "input_feature_names": feature_names,
        "target_column": TARGET_COLUMN,
        "class_labels": {
            "0": "No Diabetes (0)",
            "1": "Diabetes (1)",
        },
        "train_test_split": eval_report["split"],
        "random_state": 42,
        "model_selection_reason": (
            "Selected Random Forest as the provisional final Diabetes model based on "
            "its higher held-out test F1-score (0.6535 vs 0.6465) and higher positive-class "
            "recall (0.6111 vs 0.5926). Soft Voting Ensemble is retained as an alternative "
            "(higher test ROC-AUC 0.8220 and precision 0.7111)."
        ),
        "evaluation_metrics_step8": {
            "training_5fold_cv": rf_eval["training_5fold_cv"],
            "held_out_test": rf_eval["held_out_test"],
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "versions": get_library_versions(),
        "disclaimer": (
            "Academic research prototype only. This model is NOT medically validated "
            "and must not be used for clinical diagnosis."
        ),
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    source_unchanged = (
        source_model_path.stat().st_size,
        source_model_path.stat().st_mtime,
    ) == source_stat
    ensemble_unchanged = (
        ensemble_stat is None
        or (ensemble_model_path.stat().st_size, ensemble_model_path.stat().st_mtime)
        == ensemble_stat
    )

    print("=" * 78)
    print("STEP 10: SAVED PROVISIONAL FINAL DIABETES MODEL & METADATA")
    print("=" * 78)
    print(f"Final model saved : {final_model_path}")
    print(f"Metadata saved    : {metadata_path}")
    print(f"Source RF model unchanged      : {source_unchanged}")
    print(f"Alternative ensemble unchanged : {ensemble_unchanged}")
    print("=" * 78)


if __name__ == "__main__":
    try:
        save_final_model_and_metadata()
    except FileNotFoundError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print(f"[ERROR] Failed to save final model: {error}", file=sys.stderr)
        sys.exit(1)
