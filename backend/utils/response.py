"""
Standardized JSON response helpers for all backend modules.
"""

from flask import jsonify


def build_prediction_response(
    disease: str,
    prediction=None,
    probability=None,
    model_name=None,
    explanation=None,
    success: bool = True,
    message: str | None = None,
    status_code: int = 200,
):
    """
    Build the standardized disease prediction response payload.

    All disease prediction modules must return the same top-level structure:
    {
        "success": true,
        "disease": "<disease_key>",
        "prediction": null,
        "probability": null,
        "model_name": null,
        "explanation": null
    }
    """
    payload = {
        "success": success,
        "disease": disease,
        "prediction": prediction,
        "probability": probability,
        "model_name": model_name,
        "explanation": explanation,
    }
    if message is not None:
        payload["message"] = message
    return jsonify(payload), status_code


def build_error_response(message: str, status_code: int = 400, details=None):
    """Build a consistent JSON error response."""
    payload = {
        "success": False,
        "error": message,
    }
    if details is not None:
        payload["details"] = details
    return jsonify(payload), status_code
