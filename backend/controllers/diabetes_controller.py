"""
Controller for the Diabetes Prediction module.

Loads the verified provisional final Random Forest pipeline once at module
startup, validates incoming feature payloads in exact feature order, and
returns predicted class labels and probabilities.
"""

import json
import math
from pathlib import Path
from flask import jsonify
import joblib
import numpy as np
import pandas as pd

from config import BACKEND_DIR, PROJECT_ROOT
from database.mongodb import save_prediction_record
from utils.response import build_error_response
from utils.xai import compute_local_explanation

# Exact fallback feature order matching the PIMA Diabetes training pipeline
DEFAULT_FEATURE_ORDER = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

# Physiological columns where 0 represents an unrecorded value during training
ZERO_AS_MISSING_COLUMNS = {
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
}

DIABETES_SAVED_MODELS_DIR = (
    Path(PROJECT_ROOT) / "machine_learning" / "diabetes" / "saved_models"
)
BACKEND_DIABETES_MODELS_DIR = Path(BACKEND_DIR) / "models" / "diabetes"
MODEL_CANDIDATE_PATHS = [
    DIABETES_SAVED_MODELS_DIR / "diabetes_final_model.joblib",
    DIABETES_SAVED_MODELS_DIR / "diabetes_model.joblib",
    BACKEND_DIABETES_MODELS_DIR / "diabetes_final_model.joblib",
    BACKEND_DIABETES_MODELS_DIR / "diabetes_model.joblib",
]
METADATA_PATH = DIABETES_SAVED_MODELS_DIR / "diabetes_model_metadata.json"

_diabetes_model = None
_feature_order: list[str] = list(DEFAULT_FEATURE_ORDER)
_model_algorithm: str = "Random Forest"
_model_load_failed: bool = False


def _load_diabetes_artifacts() -> None:
    """
    Load the trained Diabetes pipeline and metadata once and cache in memory.
    Errors are recorded internally without exposing server file paths to clients.
    """
    global _diabetes_model, _feature_order, _model_algorithm, _model_load_failed

    if _diabetes_model is not None:
        return

    try:
        if METADATA_PATH.exists():
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            meta_features = metadata.get("input_feature_names")
            if isinstance(meta_features, list) and len(meta_features) == 8:
                _feature_order = meta_features
            _model_algorithm = metadata.get("selected_algorithm", "Random Forest")

        model_path = next((p for p in MODEL_CANDIDATE_PATHS if p.exists()), None)
        if model_path is None:
            _model_load_failed = True
            return

        _diabetes_model = joblib.load(model_path)
        _model_load_failed = False
    except Exception:
        _diabetes_model = None
        _model_load_failed = True


# Load once when the backend imports this controller
_load_diabetes_artifacts()


def _validate_and_parse_features(payload: dict) -> tuple[dict | None, str | None]:
    """
    Validate that all eight required Diabetes features are present and numeric.
    Returns (parsed_features_dict, error_message).
    """
    missing = [
        feat
        for feat in _feature_order
        if feat not in payload or payload[feat] is None or str(payload[feat]).strip() == ""
    ]
    if missing:
        return None, f"Missing required input feature(s): {', '.join(missing)}."

    parsed = {}
    for feat in _feature_order:
        raw_val = payload[feat]
        if isinstance(raw_val, bool):
            return None, f"Field '{feat}' must be a numeric value, not a boolean."
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError):
            return None, f"Field '{feat}' must be a valid numeric value."

        if math.isnan(num_val) or math.isinf(num_val):
            return None, f"Field '{feat}' must be a finite number."
        if num_val < 0:
            return None, f"Field '{feat}' cannot be negative."

        parsed[feat] = num_val

    return parsed, None


def predict_diabetes(payload):
    """
    Validate Diabetes input features and run inference using the cached
    Random Forest pipeline (`diabetes_final_model.joblib`).
    """
    if payload is None or not isinstance(payload, dict):
        return build_error_response(
            "Request body must be a valid JSON object.", status_code=400
        )

    if _diabetes_model is None:
        _load_diabetes_artifacts()
    if _diabetes_model is None or _model_load_failed:
        return build_error_response(
            "Diabetes prediction model is currently unavailable.", status_code=503
        )

    parsed_features, validation_error = _validate_and_parse_features(payload)
    if validation_error is not None:
        return build_error_response(validation_error, status_code=400)

    try:
        # Match training preprocessing: convert 0 in unrecorded physiological columns to NaN
        model_row = {
            feat: (np.nan if feat in ZERO_AS_MISSING_COLUMNS and val == 0 else val)
            for feat, val in parsed_features.items()
        }
        input_df = pd.DataFrame([model_row], columns=_feature_order)

        pred_class = int(_diabetes_model.predict(input_df)[0])
        probs = _diabetes_model.predict_proba(input_df)[0]

        prob_no_diabetes = round(float(probs[0]), 4)
        prob_diabetes = round(float(probs[1]), 4)
        pred_label = "No Diabetes" if pred_class == 0 else "Diabetes"

        xai_method = str(payload.get("xai_method", "SHAP")).strip().upper()
        if xai_method not in ("SHAP", "LIME"):
            xai_method = "SHAP"

        explanation = compute_local_explanation(
            "diabetes", parsed_features, method=xai_method, top_k=6
        )

        response_payload = {
            "success": True,
            "disease": "Diabetes",
            "prediction": pred_class,
            "prediction_label": pred_label,
            "probability": {
                "no_diabetes": prob_no_diabetes,
                "diabetes": prob_diabetes,
            },
            "model_name": _model_algorithm,
            "explanation": explanation,
            "message": "Prediction generated successfully",
        }

        # Non-blocking MongoDB history logging (silently skips if DB is offline)
        record_id = save_prediction_record(
            disease="diabetes",
            input_features=parsed_features,
            prediction_result={
                "prediction": pred_class,
                "probability": response_payload["probability"],
                "model_name": _model_algorithm,
                "explanation": explanation,
            },
        )
        response_payload["saved_to_history"] = record_id is not None

        return jsonify(response_payload), 200
    except Exception:
        return build_error_response(
            "An unexpected error occurred while generating the Diabetes prediction.",
            status_code=500,
        )
