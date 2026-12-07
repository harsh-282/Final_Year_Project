"""
Flask routes for the Heart Disease module.
"""

from flask import Blueprint, request
from controllers.heart_controller import predict_heart_disease

heart_bp = Blueprint("heart", __name__, url_prefix="/api/heart")


@heart_bp.route("/predict", methods=["POST"])
def heart_predict_route():
    """Handle POST /api/heart/predict requests."""
    payload = request.get_json(silent=True)
    return predict_heart_disease(payload)
