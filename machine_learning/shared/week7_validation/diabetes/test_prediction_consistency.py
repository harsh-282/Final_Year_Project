"""
Diabetes Prediction Consistency Test (Week 7).
Compares Direct Python (random_forest_pipeline.joblib),
Saved Final Model (diabetes_final_model.joblib), and Flask API (/api/diabetes/predict).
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

SYNTHETIC_DIABETES_SAMPLES: list[dict[str, Any]] = [
    {
        "name": "diabetes_synthetic_low_risk",
        "features": {
            "Pregnancies": 1,
            "Glucose": 95,
            "BloodPressure": 70,
            "SkinThickness": 22,
            "Insulin": 85,
            "BMI": 24.5,
            "DiabetesPedigreeFunction": 0.25,
            "Age": 26,
        },
    },
    {
        "name": "diabetes_synthetic_high_risk",
        "features": {
            "Pregnancies": 5,
            "Glucose": 168,
            "BloodPressure": 84,
            "SkinThickness": 34,
            "Insulin": 195,
            "BMI": 35.2,
            "DiabetesPedigreeFunction": 0.72,
            "Age": 49,
        },
    },
    {
        "name": "diabetes_synthetic_zero_unrecorded",
        "features": {
            "Pregnancies": 0,
            "Glucose": 115,
            "BloodPressure": 74,
            "SkinThickness": 0,
            "Insulin": 0,
            "BMI": 28.1,
            "DiabetesPedigreeFunction": 0.41,
            "Age": 33,
        },
    },
]


def run(api_reachable: bool | None = None) -> dict[str, Any]:
    """Execute Diabetes prediction consistency tests."""
    if api_reachable is None:
        cfg = load_config()
        health = check_health(cfg["api"]["base_url"], cfg["api"]["health_endpoint"])
        api_reachable = bool(health["reachable"])
    return run_consistency_suite("diabetes", SYNTHETIC_DIABETES_SAMPLES, api_reachable)


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
