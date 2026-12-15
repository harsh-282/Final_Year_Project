"""
CKD Edge-Case Test Suite (Week 7).
Covers all 13 required edge-case scenarios against POST /api/ckd/predict.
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

BASE_VALID_CKD: dict[str, Any] = {
    "age": 48,
    "bp": 80,
    "sg": 1.02,
    "al": 0,
    "su": 0,
    "rbc": "normal",
    "pc": "normal",
    "pcc": "notpresent",
    "ba": "notpresent",
    "bgr": 110,
    "bu": 32,
    "sc": 1.0,
    "sod": 140,
    "pot": 4.4,
    "hemo": 14.2,
    "pcv": 42,
    "wc": 7600,
    "rc": 4.9,
    "htn": "no",
    "dm": "no",
    "cad": "no",
    "appet": "good",
    "pe": "no",
    "ane": "no",
}


def build_test_cases() -> list[dict[str, Any]]:
    """Build the 13 synthetic edge-case tests for CKD."""
    missing_feat = dict(BASE_VALID_CKD)
    missing_feat.pop("hemo")

    null_feat = dict(BASE_VALID_CKD)
    null_feat["sc"] = None

    empty_str = dict(BASE_VALID_CKD)
    empty_str["bp"] = ""

    non_numeric = dict(BASE_VALID_CKD)
    non_numeric["bgr"] = "elevated"

    incorrect_count = {
        "age": 48,
        "bp": 80,
        "sg": 1.02,
    }

    negative_val = dict(BASE_VALID_CKD)
    negative_val["hemo"] = -5.0

    extreme_high = dict(BASE_VALID_CKD)
    extreme_high["bgr"] = 9999
    extreme_high["wc"] = 999999

    extreme_low = dict(BASE_VALID_CKD)
    extreme_low["age"] = 0
    extreme_low["bgr"] = 0.01

    wrong_type = dict(BASE_VALID_CKD)
    wrong_type["age"] = True

    return [
        {
            "name": "1_valid_input",
            "description": "Valid 24-feature synthetic CKD payload",
            "payload": dict(BASE_VALID_CKD),
            "expected_status_codes": [200],
            "expected_success": True,
            "expected_behaviour": "HTTP 200 with valid prediction and probabilities",
        },
        {
            "name": "2_missing_required_feature",
            "description": "Missing 'hemo' feature",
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
            "description": "Null value for 'sc'",
            "payload": null_feat,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting null value",
        },
        {
            "name": "5_empty_string",
            "description": "Empty string for 'bp'",
            "payload": empty_str,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting empty string",
        },
        {
            "name": "6_nonnumeric_value",
            "description": "Non-numeric string 'elevated' for 'bgr'",
            "payload": non_numeric,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting non-numeric value",
        },
        {
            "name": "7_incorrect_feature_count",
            "description": "Only 3 of 24 features provided",
            "payload": incorrect_count,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting incomplete feature set",
        },
        {
            "name": "8_negative_value",
            "description": "Negative value hemo=-5.0",
            "payload": negative_val,
            "expected_status_codes": [400],
            "expected_success": False,
            "expected_behaviour": "HTTP 400 rejecting negative numerical value",
        },
        {
            "name": "9_extremely_high_values",
            "description": "Extreme positive continuous values bgr=9999, wc=999999",
            "payload": extreme_high,
            "expected_status_codes": [200],
            "expected_success": True,
            "expected_behaviour": "HTTP 200 (continuous features accept non-negative finite numbers without upper cap)",
        },
        {
            "name": "10_extremely_low_values",
            "description": "Extreme low continuous values age=0, bgr=0.01",
            "payload": extreme_low,
            "expected_status_codes": [200],
            "expected_success": True,
            "expected_behaviour": "HTTP 200 (continuous features accept non-negative finite floats)",
        },
        {
            "name": "11_incorrect_data_type",
            "description": "Boolean True passed for 'age'",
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
    """Execute CKD edge-case tests."""
    cfg = load_config()
    if api_reachable is None:
        health = check_health(cfg["api"]["base_url"], cfg["api"]["health_endpoint"])
        api_reachable = bool(health["reachable"])
    disease_cfg = cfg["diseases"]["ckd"]
    return run_edge_case_suite(
        disease_key="ckd",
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
