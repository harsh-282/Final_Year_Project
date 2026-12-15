"""
Shared prediction consistency test runner comparing:
A. Direct Python original pipeline prediction
B. Saved final .joblib artifact prediction
C. Flask API prediction (when reachable)
"""

from typing import Any

from common.api_client import post_json
from common.comparison_utils import compare_three_way_predictions
from common.model_loader import (
    load_config,
    load_direct_model,
    load_saved_model,
    predict_with_model,
)


def run_consistency_suite(
    disease_key: str,
    synthetic_samples: list[dict[str, Any]],
    api_reachable: bool,
) -> dict[str, Any]:
    """Run three-way prediction consistency checks for a disease module."""
    cfg = load_config()
    disease_cfg = cfg["diseases"][disease_key]
    tolerance = float(cfg.get("probability_tolerance", 1e-5))
    api_prob_decimals = int(cfg.get("api_probability_decimal_places", 4))
    base_url = cfg["api"]["base_url"]
    endpoint = disease_cfg["endpoint"]
    timeout = int(cfg["api"].get("timeout_seconds", 10))
    prob_keys = disease_cfg["probability_keys"]

    direct_model, direct_path = load_direct_model(disease_key)
    saved_model, saved_path = load_saved_model(disease_key)

    sample_results: list[dict[str, Any]] = []
    passed = 0
    failed = 0
    blocked = 0

    for sample in synthetic_samples:
        sample_name = sample["name"]
        features = sample["features"]

        direct_res = predict_with_model(direct_model, disease_key, features)
        saved_res = predict_with_model(saved_model, disease_key, features)

        api_resp = None
        if api_reachable:
            api_resp = post_json(
                base_url=base_url,
                endpoint=endpoint,
                payload=features,
                timeout=timeout,
            )

        comparison = compare_three_way_predictions(
            direct_res=direct_res,
            saved_res=saved_res,
            api_resp=api_resp,
            prob_keys=prob_keys,
            tolerance=tolerance,
            api_prob_decimals=api_prob_decimals,
        )
        comparison["sample_name"] = sample_name
        comparison["input_features"] = features
        sample_results.append(comparison)

        status = comparison["overall_status"]
        if status == "PASS":
            passed += 1
        elif status == "BLOCKED":
            blocked += 1
        else:
            failed += 1

    if failed > 0:
        overall_status = "FAIL"
    elif blocked > 0:
        overall_status = "BLOCKED"
    else:
        overall_status = "PASS"

    return {
        "disease": disease_key,
        "display_name": disease_cfg["display_name"],
        "dataset_name": disease_cfg["dataset_name"],
        "expected_model": disease_cfg["expected_model"],
        "endpoint": endpoint,
        "direct_model_path": str(direct_path),
        "saved_model_path": str(saved_path),
        "feature_order": disease_cfg["feature_order"],
        "probability_tolerance": tolerance,
        "total_tests": len(synthetic_samples),
        "passed": passed,
        "failed": failed,
        "blocked": blocked,
        "overall_status": overall_status,
        "samples": sample_results,
    }
