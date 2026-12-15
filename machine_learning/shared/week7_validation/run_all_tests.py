"""
Week 7 Master Validation Runner
Project: An AI-Assisted Clinical Decision Support Framework Using Ensemble ML for Chronic Disease Prediction

Runs:
1. Flask API health check (/api/health)
2. Prediction consistency tests (Direct Python vs Saved .joblib vs Flask API)
   for Diabetes, Heart Disease, and CKD (original models only)
3. Edge-case tests (13 scenarios per disease)
4. Generates 6 per-task JSON reports + consolidated JSON, Markdown, and CSV summaries.
"""

import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

WEEK7_DIR = Path(__file__).resolve().parent
if str(WEEK7_DIR) not in sys.path:
    sys.path.insert(0, str(WEEK7_DIR))

from common.api_client import check_health
from common.comparison_utils import format_markdown_table, save_json_report
from common.model_loader import load_config
from diabetes.test_edge_cases import run as run_diabetes_edge
from diabetes.test_prediction_consistency import run as run_diabetes_consistency
from heart_disease.test_edge_cases import run as run_heart_edge
from heart_disease.test_prediction_consistency import run as run_heart_consistency
from ckd.test_edge_cases import run as run_ckd_edge
from ckd.test_prediction_consistency import run as run_ckd_consistency


REPORTS_DIR = WEEK7_DIR / "reports"


def _build_csv_rows(
    consistency_reports: list[dict[str, Any]],
    edge_reports: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Flatten consistency and edge-case results into CSV-ready rows."""
    rows: list[dict[str, Any]] = []

    for rep in consistency_reports:
        disease = rep["disease"]
        for sample in rep["samples"]:
            dvs = sample["direct_vs_saved"]
            sva = sample["saved_vs_api"] or {}
            api_info = sample["flask_api"] or {}
            rows.append(
                {
                    "category": "prediction_consistency",
                    "disease": disease,
                    "test_name": sample["sample_name"],
                    "status": sample["overall_status"],
                    "http_status_code": api_info.get("status_code", ""),
                    "direct_vs_saved_status": dvs["status"],
                    "direct_vs_saved_max_prob_diff": f"{dvs['max_prob_diff']:.8f}",
                    "saved_vs_api_status": sva.get("status", ""),
                    "saved_vs_api_max_prob_diff": (
                        f"{sva['max_prob_diff']:.8f}"
                        if "max_prob_diff" in sva
                        else ""
                    ),
                    "notes": sva.get("note") or sva.get("reason") or "",
                }
            )

    for rep in edge_reports:
        disease = rep["disease"]
        for case in rep["cases"]:
            rows.append(
                {
                    "category": "edge_case",
                    "disease": disease,
                    "test_name": case["test_case_name"],
                    "status": case["status"],
                    "http_status_code": (
                        case["http_status_code"]
                        if case["http_status_code"] is not None
                        else ""
                    ),
                    "direct_vs_saved_status": "",
                    "direct_vs_saved_max_prob_diff": "",
                    "saved_vs_api_status": case["status"],
                    "saved_vs_api_max_prob_diff": "",
                    "notes": case["actual_behaviour"],
                }
            )

    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write flattened validation results to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "category",
        "disease",
        "test_name",
        "status",
        "http_status_code",
        "direct_vs_saved_status",
        "direct_vs_saved_max_prob_diff",
        "saved_vs_api_status",
        "saved_vs_api_max_prob_diff",
        "notes",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown_summary(
    path: Path,
    summary: dict[str, Any],
    consistency_reports: list[dict[str, Any]],
    edge_reports: list[dict[str, Any]],
) -> None:
    """Generate a readable Markdown summary report."""
    lines: list[str] = [
        "# Week 7 – Testing & Validation Summary Report",
        "",
        f"- **Generated (UTC):** {summary['generated_at_utc']}",
        f"- **Flask Base URL:** `{summary['api_health']['base_url']}`",
        f"- **Flask Reachable:** `{summary['api_health']['reachable']}`",
        f"- **Overall Validation Status:** **{summary['overall_validation_status']}**",
        "",
        "## Totals",
        "",
        f"- **Total Tests:** {summary['totals']['total_tests']}",
        f"- **Passed:** {summary['totals']['passed']}",
        f"- **Failed:** {summary['totals']['failed']}",
        f"- **Blocked (API Unavailable):** {summary['totals']['blocked']}",
        "",
        "## Prediction Consistency Results",
        "",
    ]

    cons_rows = []
    for rep in consistency_reports:
        for sample in rep["samples"]:
            dvs = sample["direct_vs_saved"]
            sva = sample["saved_vs_api"] or {}
            cons_rows.append(
                [
                    rep["display_name"],
                    sample["sample_name"],
                    dvs["status"],
                    f"{dvs['max_prob_diff']:.2e}",
                    sva.get("status", "N/A"),
                    (
                        f"{sva['max_prob_diff']:.2e}"
                        if "max_prob_diff" in sva
                        else "N/A"
                    ),
                    sample["overall_status"],
                ]
            )
    lines.append(
        format_markdown_table(
            [
                "Disease",
                "Sample",
                "Direct vs Saved",
                "Max Diff (D vs S)",
                "Saved vs API",
                "Max Diff (S vs A)",
                "Overall",
            ],
            cons_rows,
        )
    )
    lines.append("")
    lines.append("## Edge-Case Results Summary")
    lines.append("")

    edge_rows = [
        [
            rep["display_name"],
            rep["endpoint"],
            rep["total_tests"],
            rep["passed"],
            rep["failed"],
            rep["blocked"],
            rep["overall_status"],
        ]
        for rep in edge_reports
    ]
    lines.append(
        format_markdown_table(
            ["Disease", "Endpoint", "Total", "Passed", "Failed", "Blocked", "Status"],
            edge_rows,
        )
    )
    lines.append("")

    if summary["identified_issues"]:
        lines.append("## Identified Issues")
        lines.append("")
        for issue in summary["identified_issues"]:
            lines.append(f"- {issue}")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    cfg = load_config()
    base_url = cfg["api"]["base_url"]
    health_ep = cfg["api"]["health_endpoint"]
    timeout = int(cfg["api"].get("timeout_seconds", 10))

    print("=" * 72)
    print("WEEK 7 – ML & API VALIDATION SUITE")
    print("=" * 72)

    health = check_health(base_url, health_ep, timeout=min(timeout, 5))
    api_reachable = bool(health["reachable"])
    print(f"Flask API Health ({base_url}{health_ep}): reachable={api_reachable}")
    if not api_reachable:
        print(
            f"  Notice: Flask API is unavailable ({health['error']}). "
            "API-dependent tests will be reported honestly as BLOCKED."
        )

    # 1. Prediction consistency suites
    diabetes_cons = run_diabetes_consistency(api_reachable=api_reachable)
    heart_cons = run_heart_consistency(api_reachable=api_reachable)
    ckd_cons = run_ckd_consistency(api_reachable=api_reachable)
    consistency_reports = [diabetes_cons, heart_cons, ckd_cons]

    save_json_report(REPORTS_DIR / "diabetes_prediction_consistency.json", diabetes_cons)
    save_json_report(REPORTS_DIR / "heart_disease_prediction_consistency.json", heart_cons)
    save_json_report(REPORTS_DIR / "ckd_prediction_consistency.json", ckd_cons)

    # 2. Edge-case suites
    diabetes_edge = run_diabetes_edge(api_reachable=api_reachable)
    heart_edge = run_heart_edge(api_reachable=api_reachable)
    ckd_edge = run_ckd_edge(api_reachable=api_reachable)
    edge_reports = [diabetes_edge, heart_edge, ckd_edge]

    save_json_report(REPORTS_DIR / "diabetes_edge_cases.json", diabetes_edge)
    save_json_report(REPORTS_DIR / "heart_disease_edge_cases.json", heart_edge)
    save_json_report(REPORTS_DIR / "ckd_edge_cases.json", ckd_edge)

    # 3. Aggregate totals
    all_reports = consistency_reports + edge_reports
    total_tests = sum(r["total_tests"] for r in all_reports)
    total_passed = sum(r["passed"] for r in all_reports)
    total_failed = sum(r["failed"] for r in all_reports)
    total_blocked = sum(r["blocked"] for r in all_reports)

    issues: list[str] = []
    if not api_reachable:
        issues.append(
            f"Flask backend at {base_url} was unreachable ({health['error']}); "
            "all API prediction consistency comparisons and edge-case tests are marked BLOCKED."
        )
    for rep in consistency_reports:
        for sample in rep["samples"]:
            if sample["direct_vs_saved"]["status"] == "FAIL":
                issues.append(
                    f"Direct vs Saved mismatch in {rep['disease']} ({sample['sample_name']})."
                )
            sva = sample.get("saved_vs_api") or {}
            if sva.get("status") == "FAIL":
                issues.append(
                    f"Saved vs API mismatch in {rep['disease']} ({sample['sample_name']}): "
                    f"{sva.get('note') or sva.get('reason')}"
                )
    for rep in edge_reports:
        for case in rep["cases"]:
            if case["status"] == "FAIL":
                issues.append(
                    f"Edge case failed in {rep['disease']} ({case['test_case_name']}): "
                    f"expected {case['expected_behaviour']}, got {case['actual_behaviour']}"
                )

    if total_failed > 0:
        overall_status = "FAIL"
    elif total_blocked > 0:
        overall_status = "BLOCKED (LOCAL MODEL CHECKS PASSED; API TESTS BLOCKED)"
    else:
        overall_status = "PASS"

    summary = {
        "project_title": cfg["project_title"],
        "validation_phase": cfg["validation_phase"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "api_health": {
            "base_url": base_url,
            "health_endpoint": health_ep,
            "reachable": api_reachable,
            "status_code": health["status_code"],
            "error": health["error"],
        },
        "totals": {
            "total_tests": total_tests,
            "passed": total_passed,
            "failed": total_failed,
            "blocked": total_blocked,
        },
        "overall_validation_status": overall_status,
        "identified_issues": issues,
        "consistency_summary": [
            {
                "disease": r["disease"],
                "expected_model": r["expected_model"],
                "total": r["total_tests"],
                "passed": r["passed"],
                "failed": r["failed"],
                "blocked": r["blocked"],
                "overall_status": r["overall_status"],
            }
            for r in consistency_reports
        ],
        "edge_case_summary": [
            {
                "disease": r["disease"],
                "endpoint": r["endpoint"],
                "total": r["total_tests"],
                "passed": r["passed"],
                "failed": r["failed"],
                "blocked": r["blocked"],
                "overall_status": r["overall_status"],
            }
            for r in edge_reports
        ],
    }

    save_json_report(REPORTS_DIR / "week7_validation_summary.json", summary)
    _write_markdown_summary(
        REPORTS_DIR / "week7_validation_summary.md",
        summary,
        consistency_reports,
        edge_reports,
    )
    _write_csv(
        REPORTS_DIR / "week7_validation_results.csv",
        _build_csv_rows(consistency_reports, edge_reports),
    )

    print("-" * 72)
    print(f"Total Tests : {total_tests}")
    print(f"Passed      : {total_passed}")
    print(f"Failed      : {total_failed}")
    print(f"Blocked     : {total_blocked}")
    print(f"Overall     : {overall_status}")
    print(f"Reports dir : {REPORTS_DIR}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
