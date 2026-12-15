"""
Heart Disease Edge-Case Test Suite (Week 7).
Covers all 13 required edge-case scenarios against POST /api/heart/predict.
Uses synthetic inputs only.
"""

import sys
from pathlib import Path
from typing import Any

WEEK7_DIR = Path(__file__).resolve().parent.parent
if str(WEEK7_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK7_DIR))

from common.api_client import check_health
from common.edge_case_runner import run_edge_case_suite
from common.model_loader import load_config

BASE_VALID_HEART: dict[str, Any] = {
    "age": 54,
    "sex": 1,
    "cp": 3,
    "trestbps": 130,
    "chol": 236,
    "fbs": 0,
    "restecg": 0,
    "thalach": 152,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 1,
    "ca": 0,
    "thal": 3,
}


def build_test_cases() -> list[dict[str, Any]]:
    """Build the 13 synthetic edge-case tests for Heart Disease."""
    missing_feat = dict(BASE_VALID_HEART)
    missing_feat.pop("thal")

    null_feat = dict(BASE_VALID_HEART)
    null_feat["chol"] = None

    empty_str = dict(BASE_VALID_HEART)
    empty_str["trestbps"] = ""

    non_numeric = dict(BASE_VALID_HEART)
    non_numeric["age"] = "fifty_four"

    incorrect_count = {
        "age": 54,
        "sex": 1,
        "cp": 3,
    }

    negative_val = dict(BASE_VALID_HEART)
    negative_val["chol"] = -100

    extreme_high = dict(BASE_VALID_HEART)
    extreme_high["age"] = 999
    extreme_high["chol"] = 9999

    extreme_low = dict(BASE_VALID_HEART)
    extreme_low["age"] = 0
    extreme_low["trestbps"] = 0
    extreme_low["oldpeak"] = 0

    wrong_type = dict(BASE_VALID_HEART)
    wrong_type["sex"] = True

    return [
        {
            "name": "1_valid_input",
            "description": "Valid 13-feature synthetic Heart Disease payload",
            "payload": dict(BASE_VALID_HEART),
            "expected_status_codes": [200],
            "expected_success": True,
            "expected_behaviour": "HTTP 200 with valid prediction and probabilities",
        },
        {
            "name": "2_missing_required_feature",
            "description": "Missing 'thal' feature",
            "payload": missing_feat,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting missing required feature",
        },
        {
            "name": "3_empty_json_body",
            "description": "Empty JSON object {}",
            "payload": {},
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting empty payload",
        },
        {
            "name": "4_null_feature_value",
            "description": "Null value for 'chol'",
            "payload": null_feat,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting null value",
        },
        {
            "name": "5_empty_string",
            "description": "Empty string for 'trestbps'",
            "payload": empty_str,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting empty string",
        },
        {
            "name": "6_nonnumeric_value",
            "description": "Non-numeric string 'fifty_four' for 'age'",
            "payload": non_numeric,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting non-numeric value",
        },
        {
            "name": "7_incorrect_feature_count",
            "description": "Only 3 of 13 features provided",
            "payload": incorrect_count,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting incomplete feature set",
        },
        {
            "name": "8_negative_value",
            "description": "Negative value chol=-100",
            "payload": negative_val,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting negative numerical value",
        },
        {
            "name": "9_extremely_high_values",
            "description": "Extreme positive continuous values age=999, chol=9999",
            "payload": extreme_high,
            "expected_status_codes": [200],
            "expected_success": True,
            "expected_behaviour": "HTTP 200 (continuous features accept non-negative finite numbers without upper cap)",
        },
        {
            "name": "10_extremely_low_values",
            "description": "Extreme low continuous values age=0, trestbps=0, oldpeak=0",
            "payload": extreme_low,
            "expected_status_codes": [200],
            "expected_success": True,
            "expected_behaviour": "HTTP 200 (continuous features accept 0.0)",
        },
        {
            "name": "11_incorrect_data_type",
            "description": "Boolean True passed for 'sex'",
            "payload": wrong_type,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting boolean type",
        },
        {
            "name": "12_malformed_json",
            "description": "Syntactically invalid JSON bytes",
            "raw_bytes": b"{invalid_json",
            "content_type": "application/json",
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting malformed JSON",
        },
        {
            "name": "13_unsupported_input_format",
            "description": "JSON array [1, 2, 3] instead of JSON object",
            "payload": [1, 2, 3],
            "expected_status_codes": [400, 415],
            "expected_success": False,
            "expected_behaviour": "HTTP 400/415 rejecting non-object JSON payload",
        },
    ]


def run(api_reachable: bool | None = None) -> dict[str, Any]:
    """Execute Heart Disease edge-case tests."""
    cfg = load_config()
    if api_reachable is None:
        health = check_health(cfg["api"]["base_url"], cfg["api"]["health_endpoint"])
        api_reachable = bool(health["reachable"])
    disease_cfg = cfg["diseases"]["heart_disease"]
    return run_edge_case_suite(
        disease_key="heart_disease",
        display_name=disease_cfg["display_name"],
        base_url=cfg["api"]["base_url"],
        endpoint=disease_cfg["endpoint"],
        test_cases=build_test_cases(),
        api_reachable=api_reachable,
        timeout=int(cfg["api"].get("timeout_seconds", 10)),
    )


if __name__ == "__main__":
    import json

    print(json.dumps(run(), indent=2))
