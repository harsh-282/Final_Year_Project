"""
Diabetes Edge-Case Test Suite (Week 7).
Covers all 13 required edge-case scenarios against POST /api/diabetes/predict.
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

BASE_VALID_DIABETES: dict[str, Any] = {
    "Pregnancies": 2,
    "Glucose": 120,
    "BloodPressure": 72,
    "SkinThickness": 25,
    "Insulin": 100,
    "BMI": 27.5,
    "DiabetesPedigreeFunction": 0.45,
    "Age": 34,
}


def build_test_cases() -> list[dict[str, Any]]:
    """Build the 13 synthetic edge-case tests for Diabetes."""
    missing_feat = dict(BASE_VALID_DIABETES)
    missing_feat.pop("Glucose")

    null_feat = dict(BASE_VALID_DIABETES)
    null_feat["BMI"] = None

    empty_str = dict(BASE_VALID_DIABETES)
    empty_str["Age"] = ""

    non_numeric = dict(BASE_VALID_DIABETES)
    non_numeric["Glucose"] = "high_glucose"

    incorrect_count = {
        "Pregnancies": 2,
        "Glucose": 120,
    }

    negative_val = dict(BASE_VALID_DIABETES)
    negative_val["Glucose"] = -15

    extreme_high = dict(BASE_VALID_DIABETES)
    extreme_high["Glucose"] = 99999
    extreme_high["Insulin"] = 50000

    extreme_low = dict(BASE_VALID_DIABETES)
    extreme_low["Glucose"] = 0.0001
    extreme_low["BMI"] = 0.0001

    wrong_type = dict(BASE_VALID_DIABETES)
    wrong_type["Pregnancies"] = True

    return [
        {
            "name": "1_valid_input",
            "description": "Valid 8-feature synthetic Diabetes payload",
            "payload": dict(BASE_VALID_DIABETES),
            "expected_status_codes": [200],
            "expected_success": True,
            "expected_behaviour": "HTTP 200 with valid prediction and probabilities",
        },
        {
            "name": "2_missing_required_feature",
            "description": "Missing 'Glucose' feature",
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
            "description": "Null value for 'BMI'",
            "payload": null_feat,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting null value",
        },
        {
            "name": "5_empty_string",
            "description": "Empty string for 'Age'",
            "payload": empty_str,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting empty string",
        },
        {
            "name": "6_nonnumeric_value",
            "description": "Non-numeric string 'high_glucose' for 'Glucose'",
            "payload": non_numeric,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting non-numeric value",
        },
        {
            "name": "7_incorrect_feature_count",
            "description": "Only 2 of 8 features provided",
            "payload": incorrect_count,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting incomplete feature set",
        },
        {
            "name": "8_negative_value",
            "description": "Negative value Glucose=-15",
            "payload": negative_val,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting negative numerical value",
        },
        {
            "name": "9_extremely_high_values",
            "description": "Extreme positive values Glucose=99999, Insulin=50000",
            "payload": extreme_high,
            "expected_status_codes": [200],
            "expected_success": True,
            "expected_behaviour": "HTTP 200 (controller validates non-negative finite numbers without upper cap)",
        },
        {
            "name": "10_extremely_low_values",
            "description": "Extreme low positive values Glucose=0.0001, BMI=0.0001",
            "payload": extreme_low,
            "expected_status_codes": [200],
            "expected_success": True,
            "expected_behaviour": "HTTP 200 (controller accepts non-negative finite floats)",
        },
        {
            "name": "11_incorrect_data_type",
            "description": "Boolean True passed for 'Pregnancies'",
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
    """Execute Diabetes edge-case tests."""
    cfg = load_config()
    if api_reachable is None:
        health = check_health(cfg["api"]["base_url"], cfg["api"]["health_endpoint"])
        api_reachable = bool(health["reachable"])
    disease_cfg = cfg["diseases"]["diabetes"]
    return run_edge_case_suite(
        disease_key="diabetes",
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
