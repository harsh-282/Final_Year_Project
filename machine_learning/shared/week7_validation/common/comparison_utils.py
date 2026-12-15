"""
Comparison and reporting helpers for Week 7 prediction consistency and edge-case tests.
"""

import json
from pathlib import Path
from typing import Any


def save_json_report(path: Path, data: dict[str, Any]) -> None:
    """Write a JSON report with UTF-8 encoding and clean indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def format_markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Format a Markdown table without external dependencies."""
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def compare_three_way_predictions(
    direct_res: dict[str, Any],
    saved_res: dict[str, Any],
    api_resp: dict[str, Any] | None,
    prob_keys: dict[str, str],
    tolerance: float = 1e-5,
    api_prob_decimals: int = 4,
) -> dict[str, Any]:
    """
    Compare Direct Python, Saved .joblib, and Flask API predictions.
    Returns detailed comparison metrics and honest PASS/FAIL/BLOCKED status.
    """
    direct_vs_saved_class_match = direct_res["prediction"] == saved_res["prediction"]
    direct_vs_saved_neg_diff = abs(
        direct_res["prob_negative"] - saved_res["prob_negative"]
    )
    direct_vs_saved_pos_diff = abs(
        direct_res["prob_positive"] - saved_res["prob_positive"]
    )
    direct_vs_saved_max_diff = max(direct_vs_saved_neg_diff, direct_vs_saved_pos_diff)
    direct_vs_saved_pass = (
        direct_vs_saved_class_match and direct_vs_saved_max_diff <= tolerance
    )

    result: dict[str, Any] = {
        "direct_prediction": direct_res,
        "saved_prediction": saved_res,
        "direct_vs_saved": {
            "class_match": direct_vs_saved_class_match,
            "max_prob_diff": direct_vs_saved_max_diff,
            "within_tolerance": direct_vs_saved_max_diff <= tolerance,
            "status": "PASS" if direct_vs_saved_pass else "FAIL",
        },
        "flask_api": None,
        "saved_vs_api": None,
        "overall_status": "BLOCKED",
    }

    if api_resp is None or not api_resp.get("reachable"):
        result["saved_vs_api"] = {
            "status": "BLOCKED",
            "reason": (
                api_resp.get("error")
                if api_resp
                else "Flask API is not reachable."
            ),
        }
        result["overall_status"] = "BLOCKED" if direct_vs_saved_pass else "FAIL"
        return result

    status_code = api_resp.get("status_code")
    body = api_resp.get("body")
    if status_code != 200 or not isinstance(body, dict) or not body.get("success"):
        result["flask_api"] = {
            "status_code": status_code,
            "body": body,
        }
        result["saved_vs_api"] = {
            "status": "FAIL",
            "reason": f"Expected HTTP 200 with success=true, got {status_code}: {body}",
        }
        result["overall_status"] = "FAIL"
        return result

    api_pred = int(body["prediction"])
    probs = body.get("probability", {})
    api_prob_neg = float(probs[prob_keys["negative"]])
    api_prob_pos = float(probs[prob_keys["positive"]])

    saved_vs_api_class_match = saved_res["prediction"] == api_pred
    neg_diff = abs(saved_res["prob_negative"] - api_prob_neg)
    pos_diff = abs(saved_res["prob_positive"] - api_prob_pos)
    max_diff = max(neg_diff, pos_diff)

    rounded_neg_diff = abs(round(saved_res["prob_negative"], api_prob_decimals) - api_prob_neg)
    rounded_pos_diff = abs(round(saved_res["prob_positive"], api_prob_decimals) - api_prob_pos)
    rounded_max_diff = max(rounded_neg_diff, rounded_pos_diff)

    rounding_bound = 0.5 * (10 ** (-api_prob_decimals))
    within_raw_tol = max_diff <= tolerance
    within_rounding_contract = (rounded_max_diff <= tolerance) and (max_diff <= rounding_bound + 1e-12)
    saved_vs_api_pass = saved_vs_api_class_match and within_rounding_contract

    result["flask_api"] = {
        "status_code": status_code,
        "prediction": api_pred,
        "prediction_label": body.get("prediction_label"),
        "prob_negative": api_prob_neg,
        "prob_positive": api_prob_pos,
        "model_name": body.get("model_name"),
    }
    result["saved_vs_api"] = {
        "class_match": saved_vs_api_class_match,
        "prob_negative_diff": neg_diff,
        "prob_positive_diff": pos_diff,
        "max_prob_diff": max_diff,
        "rounded_max_prob_diff": rounded_max_diff,
        "api_probability_decimal_places": api_prob_decimals,
        "within_tolerance": within_raw_tol,
        "within_rounding_contract": within_rounding_contract,
        "note": (
            None
            if within_raw_tol
            else (
                f"Exact match after {api_prob_decimals}-decimal API rounding "
                f"(raw diff {max_diff:.2e} <= {rounding_bound:.1e})."
                if within_rounding_contract
                else "Difference exceeds 4-decimal rounding margin."
            )
        ),
        "status": "PASS" if saved_vs_api_pass else "FAIL",
    }
    result["overall_status"] = (
        "PASS"
        if (direct_vs_saved_pass and saved_vs_api_pass)
        else "FAIL"
    )
    return result
