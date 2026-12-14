"""
Controller for the Heart Disease Prediction module.

Loads the verified Cleveland Heart Disease pipeline (`heart_model.joblib`) once
at module startup, validates incoming feature payloads in exact feature order,
persists predictions to MongoDB Atlas (non-blocking), and returns standardized
predictions and probabilities.
"""

import json
import math
from pathlib import Path
from flask import jsonify
import joblib
import pandas as pd

from config import BACKEND_DIR, PROJECT_ROOT
from database.mongodb import save_prediction_record
from utils.response import build_error_response
from utils.xai import compute_local_explanation

# Exact fallback feature order matching the Cleveland Heart Disease pipeline
DEFAULT_FEATURE_ORDER = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

# Allowed discrete values for categorical / ordinal Cleveland features
ALLOWED_DISCRETE_VALUES = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
    "ca": {0, 1, 2, 3},
    "thal": {3, 6, 7},
}

HEART_SAVED_MODELS_DIR = (
    Path(PROJECT_ROOT) / "machine_learning" / "heart_disease" / "saved_models"
)
BACKEND_HEART_MODELS_DIR = Path(BACKEND_DIR) / "models" / "heart"
MODEL_CANDIDATE_PATHS = [
    HEART_SAVED_MODELS_DIR / "heart_model.joblib",
    HEART_SAVED_MODELS_DIR / "heart_final_model.joblib",
    BACKEND_HEART_MODELS_DIR / "heart_model.joblib",
    BACKEND_HEART_MODELS_DIR / "heart_final_model.joblib",
]
METADATA_PATH = HEART_SAVED_MODELS_DIR / "heart_model_metadata.json"

_heart_model = None
_feature_order: list[str] = list(DEFAULT_FEATURE_ORDER)
_model_algorithm: str = "Logistic Regression"
_model_load_failed: bool = False


def _load_heart_artifacts() -> None:
    """
    Load the trained Heart Disease pipeline and metadata once and cache in memory.
    Errors are recorded internally without exposing server file paths to clients.
    """
    global _heart_model, _feature_order, _model_algorithm, _model_load_failed

    if _heart_model is not None:
        return

    try:
        if METADATA_PATH.exists():
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            meta_features = metadata.get("expected_input_feature_order")
            if isinstance(meta_features, list) and len(meta_features) == 13:
                _feature_order = meta_features
            _model_algorithm = metadata.get("selected_algorithm", "Logistic Regression")

        model_path = next((p for p in MODEL_CANDIDATE_PATHS if p.exists()), None)
        if model_path is None:
            _model_load_failed = True
            return

        _heart_model = joblib.load(model_path)
        _model_load_failed = False
    except Exception:
        _heart_model = None
        _model_load_failed = True


# Load once when the backend imports this controller
_load_heart_artifacts()


def _validate_and_parse_features(payload: dict) -> tuple[dict | None, str | None]:
    """
    Validate that all 13 required Cleveland Heart Disease features are present,
    numeric, finite, and within valid categorical/clinical ranges.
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

        if feat in ALLOWED_DISCRETE_VALUES:
            if not num_val.is_integer() or int(num_val) not in ALLOWED_DISCRETE_VALUES[feat]:
                allowed_str = ", ".join(str(v) for v in sorted(ALLOWED_DISCRETE_VALUES[feat]))
                return None, f"Field '{feat}' must be one of: {allowed_str}."
            parsed[feat] = int(num_val)
        else:
            parsed[feat] = num_val

    return parsed, None


def predict_heart_disease(payload):
    """
    Validate Heart Disease input features and run inference using the cached
    pipeline (`heart_model.joblib`).
    """
    if payload is None or not isinstance(payload, dict):
        return build_error_response(
            "Request body must be a valid JSON object.", status_code=400
        )

    if _heart_model is None:
        _load_heart_artifacts()
    if _heart_model is None or _model_load_failed:
        return build_error_response(
            "Heart Disease prediction model is currently unavailable.", status_code=503
        )

    parsed_features, validation_error = _validate_and_parse_features(payload)
    if validation_error is not None:
        return build_error_response(validation_error, status_code=400)

    xai_method = str(payload.get("xai_method", "SHAP")).strip().upper()
    if xai_method not in ("SHAP", "LIME"):
        xai_method = "SHAP"

    try:
        input_df = pd.DataFrame([parsed_features], columns=_feature_order)

        pred_class = int(_heart_model.predict(input_df)[0])
        probs = _heart_model.predict_proba(input_df)[0]

        prob_no_heart = round(float(probs[0]), 4)
        prob_heart = round(float(probs[1]), 4)
        pred_label = "No Heart Disease" if pred_class == 0 else "Heart Disease"

        explanation = compute_local_explanation(
            "heart_disease", parsed_features, method=xai_method, top_k=6
        )

        response_payload = {
            "success": True,
            "disease": "heart_disease",
            "prediction": pred_class,
            "prediction_label": pred_label,
            "probability": {
                "no_heart_disease": prob_no_heart,
                "heart_disease": prob_heart,
            },
            "model_name": _model_algorithm,
            "explanation": explanation,
            "message": "Prediction generated successfully",
        }

        # Non-blocking MongoDB history logging (silently skips if DB is offline)
        record_id = save_prediction_record(
            disease="heart_disease",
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
            "An unexpected error occurred while generating the Heart Disease prediction.",
            status_code=500,
        )
