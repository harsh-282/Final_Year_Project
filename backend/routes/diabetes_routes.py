"""
Flask routes for the Diabetes module.
"""

from flask import Blueprint, request
from controllers.diabetes_controller import predict_diabetes

diabetes_bp = Blueprint("diabetes", __name__, url_prefix="/api/diabetes")


@diabetes_bp.route("/predict", methods=["POST"])
def diabetes_predict_route():
    """Handle POST /api/diabetes/predict requests."""
    payload = request.get_json(silent=True)
    return predict_diabetes(payload)
