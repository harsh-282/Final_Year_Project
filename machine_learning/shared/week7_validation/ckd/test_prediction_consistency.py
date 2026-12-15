"""
CKD Prediction Consistency Test (Week 7).
Compares Direct Python (ckd_selected_tuned_pipeline.joblib),
Saved Final Model (ckd_model.joblib), and Flask API (/api/ckd/predict).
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

SYNTHETIC_CKD_SAMPLES: list[dict[str, Any]] = [
    {
        "name": "ckd_synthetic_low_risk",
        "features": {
            "age": 38,
            "bp": 76,
            "sg": 1.02,
            "al": 0,
            "su": 0,
            "rbc": "normal",
            "pc": "normal",
            "pcc": "notpresent",
            "ba": "notpresent",
            "bgr": 98,
            "bu": 28,
            "sc": 0.9,
            "sod": 141,
            "pot": 4.2,
            "hemo": 14.8,
            "pcv": 44,
            "wc": 7200,
            "rc": 5.1,
            "htn": "no",
            "dm": "no",
            "cad": "no",
            "appet": "good",
            "pe": "no",
            "ane": "no",
        },
    },
    {
        "name": "ckd_synthetic_high_risk",
        "features": {
            "age": 62,
            "bp": 90,
            "sg": 1.01,
            "al": 3,
            "su": 1,
            "rbc": "abnormal",
            "pc": "abnormal",
            "pcc": "present",
            "ba": "notpresent",
            "bgr": 210,
            "bu": 78,
            "sc": 3.4,
            "sod": 132,
            "pot": 5.3,
            "hemo": 9.4,
            "pcv": 29,
            "wc": 9800,
            "rc": 3.5,
            "htn": "yes",
            "dm": "yes",
            "cad": "no",
            "appet": "poor",
            "pe": "yes",
            "ane": "yes",
        },
    },
]


def run(api_reachable: bool | None = None) -> dict[str, Any]:
    """Execute CKD prediction consistency tests."""
    if api_reachable is None:
        cfg = load_config()
        health = check_health(cfg["api"]["base_url"], cfg["api"]["health_endpoint"])
        api_reachable = bool(health["reachable"])
    return run_consistency_suite("ckd", SYNTHETIC_CKD_SAMPLES, api_reachable)


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
