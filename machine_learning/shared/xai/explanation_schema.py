"""
Standardized JSON schema builders for SHAP and LIME explanations across
Diabetes, Heart Disease, and Chronic Kidney Disease (CKD).
"""

from datetime import datetime, timezone
import math
from typing import Any
import numpy as np

STANDARD_DISCLAIMER = (
    "This is an AI-generated prediction for research and decision-support "
    "purposes, not a medical diagnosis."
)

DISEASE_ALIASES = {
    "diabetes": "diabetes",
    "heart": "heart_disease",
    "heart_disease": "heart_disease",
    "ckd": "ckd",
}


def normalize_disease_key(disease: str) -> str:
    """Normalize disease identifiers into 'diabetes', 'heart_disease', or 'ckd'."""
    key = str(disease).strip().lower()
    if key not in DISEASE_ALIASES:
        raise ValueError(
            f"Unsupported disease '{disease}'. Expected one of: diabetes, heart_disease, ckd."
        )
    return DISEASE_ALIASES[key]


def to_json_safe(value: Any) -> Any:
    """Convert NumPy scalars/NaNs into standard JSON-serializable Python types."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return None
        return round(fval, 5)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (int, str)):
        return value
    return str(value)


def build_standardized_explanation_response(
    disease: str,
    model_name: str,
    pred_class: int,
    pred_label: str,
    probability: float,
    method: str,
    local_features: list[dict],
    global_importance: list[dict],
) -> dict:
    """
    Build the unified explanation JSON response shared across all 3 diseases.
    SHAP and LIME contributions are kept strictly separate and never combined.
    """
    clean_features = []
    for item in local_features:
        contrib = float(item["contribution"])
        clean_features.append(
            {
                "feature": str(item["feature"]),
                "value": to_json_safe(item.get("value")),
                "contribution": round(contrib, 5),
                "direction": "positive" if contrib >= 0 else "negative",
            }
        )

    clean_global = [
        {
            "feature": str(item["feature"]),
            "importance": round(float(item["importance"]), 5),
        }
        for item in global_importance
    ]

    return {
        "disease": normalize_disease_key(disease),
        "model_name": str(model_name),
        "prediction": {
            "class": int(pred_class),
            "label": str(pred_label),
            "probability": round(float(probability), 4),
        },
        "explanation": {
            "method": str(method).upper(),
            "type": "local",
            "features": clean_features,
        },
        "global_feature_importance": clean_global,
        "disclaimer": STANDARD_DISCLAIMER,
    }


def build_history_record(
    standardized_response: dict,
    top_n: int = 5,
    created_at: str | None = None,
) -> dict:
    """
    Build the standardized prediction + explanation history schema for MongoDB
    persistence by the backend team.
    """
    features = standardized_response.get("explanation", {}).get("features", [])
    return {
        "disease": standardized_response["disease"],
        "model_name": standardized_response["model_name"],
        "prediction": standardized_response["prediction"]["class"],
        "probability": standardized_response["prediction"]["probability"],
        "explanation_method": standardized_response["explanation"]["method"],
        "top_features": features[:top_n],
        "created_at": created_at or datetime.now(timezone.utc).isoformat(),
    }
