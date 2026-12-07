"""
Shared system routes: health checks and prediction history retrieval.
"""

from flask import Blueprint, jsonify, request
from database.mongodb import check_db_status, get_prediction_history

common_bp = Blueprint("common", __name__, url_prefix="/api")


@common_bp.route("/health", methods=["GET"])
def health_check():
    """Return service health and non-blocking MongoDB connectivity status."""
    db_status = check_db_status()
    return (
        jsonify(
            {
                "success": True,
                "status": "ok",
                "service": "Clinical Decision Support Framework API",
                "modules": ["heart_disease", "diabetes", "ckd"],
                "database": db_status,
            }
        ),
        200,
    )


@common_bp.route("/history", methods=["GET"])
def prediction_history():
    """
    Return recent prediction records if MongoDB is connected.

    Supports optional query parameters:
    - disease: filter by disease key ('heart_disease', 'diabetes', 'ckd')
    - limit: maximum number of records (default 20, max 100)
    """
    disease = request.args.get("disease")
    raw_limit = request.args.get("limit", default="20")
    try:
        limit = int(raw_limit)
    except ValueError:
        limit = 20

    db_status = check_db_status()
    records = get_prediction_history(disease=disease, limit=limit)

    return (
        jsonify(
            {
                "success": True,
                "database": db_status,
                "count": len(records),
                "history": records,
            }
        ),
        200,
    )
