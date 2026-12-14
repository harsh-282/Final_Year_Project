"""
Controller for the Chronic Kidney Disease (CKD) Prediction module.

Loads the verified CKD Soft Voting ensemble (`ckd_model.joblib`) once at
startup, validates all 24 clinical predictors, computes SHAP/LIME explanations
(non-blocking), persists predictions to MongoDB Atlas, and returns standardized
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

# Exact 24-feature order matching `ckd_model_metadata.json`
DEFAULT_FEATURE_ORDER = [
    "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr",
    "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc", "htn", "dm",
    "cad", "appet", "pe", "ane",
]

NUMERIC_FEATURES = {
    "age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
    "sod", "pot", "hemo", "pcv", "wc", "rc",
}

CATEGORICAL_ALLOWED = {
    "rbc": {"normal", "abnormal"},
    "pc": {"normal", "abnormal"},
    "pcc": {"present", "notpresent"},
    "ba": {"present", "notpresent"},
    "htn": {"yes", "no"},
    "dm": {"yes", "no"},
    "cad": {"yes", "no"},
    "appet": {"good", "poor"},
    "pe": {"yes", "no"},
    "ane": {"yes", "no"},
}

ORDINAL_ALLOWED = {
    "sg": {1.005, 1.01, 1.015, 1.02, 1.025},
    "al": {0.0, 1.0, 2.0, 3.0, 4.0, 5.0},
    "su": {0.0, 1.0, 2.0, 3.0, 4.0, 5.0},
}

CKD_SAVED_MODELS_DIR = (
    Path(PROJECT_ROOT) / "machine_learning" / "ckd" / "saved_models"
)
BACKEND_CKD_MODELS_DIR = Path(BACKEND_DIR) / "models" / "ckd"
MODEL_CANDIDATE_PATHS = [
    CKD_SAVED_MODELS_DIR / "ckd_model.joblib",
    CKD_SAVED_MODELS_DIR / "ckd_final_model.joblib",
    BACKEND_CKD_MODELS_DIR / "ckd_model.joblib",
    BACKEND_CKD_MODELS_DIR / "ckd_final_model.joblib",
]
METADATA_PATH = CKD_SAVED_MODELS_DIR / "ckd_model_metadata.json"

_ckd_model = None
_feature_order: list[str] = list(DEFAULT_FEATURE_ORDER)
_model_algorithm: str = "Soft Voting (Tuned)"
_model_load_failed: bool = False


def _load_ckd_artifacts() -> None:
    """Load the trained CKD pipeline and metadata once and cache in memory."""
    global _ckd_model, _feature_order, _model_algorithm, _model_load_failed

    if _ckd_model is not None:
        return

    try:
        if METADATA_PATH.exists():
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            meta_features = metadata.get("expected_input_feature_order")
            if isinstance(meta_features, list) and len(meta_features) == 24:
                _feature_order = meta_features
            _model_algorithm = metadata.get("selected_algorithm", "Soft Voting (Tuned)")

        model_path = next((p for p in MODEL_CANDIDATE_PATHS if p.exists()), None)
        if model_path is None:
            _model_load_failed = True
            return

        _ckd_model = joblib.load(model_path)
        _model_load_failed = False
    except Exception:
        _ckd_model = None
        _model_load_failed = True


_load_ckd_artifacts()


def _validate_and_parse_features(payload: dict) -> tuple[dict | None, str | None]:
    """
    Validate all 24 required CKD features (14 numeric/ordinal, 10 categorical).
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
        if feat in CATEGORICAL_ALLOWED:
            str_val = str(raw_val).strip().lower()
            if str_val not in CATEGORICAL_ALLOWED[feat]:
                allowed_str = ", ".join(sorted(CATEGORICAL_ALLOWED[feat]))
                return None, f"Field '{feat}' must be one of: {allowed_str}."
            parsed[feat] = str_val
        else:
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

            if feat in ORDINAL_ALLOWED and num_val not in ORDINAL_ALLOWED[feat]:
                allowed_str = ", ".join(str(v) for v in sorted(ORDINAL_ALLOWED[feat]))
                return None, f"Field '{feat}' must be one of: {allowed_str}."

            parsed[feat] = num_val

    return parsed, None


def predict_ckd(payload):
    """
    Validate CKD input features and run inference using `ckd_model.joblib`,
    with optional SHAP/LIME explanation and non-blocking MongoDB logging.
    """
    if payload is None or not isinstance(payload, dict):
        return build_error_response(
            "Request body must be a valid JSON object.", status_code=400
        )

    if _ckd_model is None:
        _load_ckd_artifacts()
    if _ckd_model is None or _model_load_failed:
        return build_error_response(
            "CKD prediction model is currently unavailable.", status_code=503
        )

    parsed_features, validation_error = _validate_and_parse_features(payload)
    if validation_error is not None:
        return build_error_response(validation_error, status_code=400)

    xai_method = str(payload.get("xai_method", "SHAP")).strip().upper()
    if xai_method not in ("SHAP", "LIME"):
        xai_method = "SHAP"

    try:
        input_df = pd.DataFrame([parsed_features], columns=_feature_order)
        for col in CATEGORICAL_ALLOWED:
            input_df[col] = input_df[col].astype(object)

        pred_class = int(_ckd_model.predict(input_df)[0])
        probs = _ckd_model.predict_proba(input_df)[0]

        prob_not_ckd = round(float(probs[0]), 4)
        prob_ckd = round(float(probs[1]), 4)
        pred_label = "Not CKD" if pred_class == 0 else "CKD"

        explanation = compute_local_explanation(
            "ckd", parsed_features, method=xai_method, top_k=6
        )

        response_payload = {
            "success": True,
            "disease": "ckd",
            "prediction": pred_class,
            "prediction_label": pred_label,
            "probability": {
                "not_ckd": prob_not_ckd,
                "ckd": prob_ckd,
            },
            "model_name": _model_algorithm,
            "explanation": explanation,
            "message": "Prediction generated successfully",
        }

        record_id = save_prediction_record(
            disease="ckd",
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
            "An unexpected error occurred while generating the CKD prediction.",
            status_code=500,
        )
