"""
Heart Disease Prediction Consistency Test (Week 7).
Compares Direct Python (heart_selected_tuned_pipeline.joblib),
Saved Final Model (heart_model.joblib), and Flask API (/api/heart/predict).
Uses synthetic inputs only.
"""

import sys
from pathlib import Path
from typing import Any

WEEK7_DIR = Path(__file__).resolve().parent.parent
if str(WEEK7_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK7_DIR))

from common.api_client import check_health
from common.consistency_runner import run_consistency_suite
from common.model_loader import load_config

SYNTHETIC_HEART_SAMPLES: list[dict[str, Any]] = [
    {
        "name": "heart_synthetic_low_risk",
        "features": {
            "age": 41,
            "sex": 0,
            "cp": 2,
            "trestbps": 118,
            "chol": 204,
            "fbs": 0,
            "restecg": 0,
            "thalach": 172,
            "exang": 0,
            "oldpeak": 0.2,
            "slope": 1,
            "ca": 0,
            "thal": 3,
        },
    },
    {
        "name": "heart_synthetic_high_risk",
        "features": {
            "age": 64,
            "sex": 1,
            "cp": 4,
            "trestbps": 152,
            "chol": 286,
            "fbs": 1,
            "restecg": 2,
            "thalach": 114,
            "exang": 1,
            "oldpeak": 2.8,
            "slope": 2,
            "ca": 2,
            "thal": 7,
        },
    },
]


def run(api_reachable: bool | None = None) -> dict[str, Any]:
    """Execute Heart Disease prediction consistency tests."""
    if api_reachable is None:
        cfg = load_config()
        health = check_health(cfg["api"]["base_url"], cfg["api"]["health_endpoint"])
        api_reachable = bool(health["reachable"])
    return run_consistency_suite("heart_disease", SYNTHETIC_HEART_SAMPLES, api_reachable)


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
