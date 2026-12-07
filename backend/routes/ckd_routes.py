"""
Flask routes for the Chronic Kidney Disease (CKD) module.
"""

from flask import Blueprint, request
from controllers.ckd_controller import predict_ckd

ckd_bp = Blueprint("ckd", __name__, url_prefix="/api/ckd")


@ckd_bp.route("/predict", methods=["POST"])
def ckd_predict_route():
    """Handle POST /api/ckd/predict requests."""
    payload = request.get_json(silent=True)
    return predict_ckd(payload)
