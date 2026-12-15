"""
Shared edge-case test execution and reporting helper for Week 7 validation.
"""

from typing import Any

from common.api_client import post_json, post_raw


def run_edge_case_suite(
    disease_key: str,
    display_name: str,
    base_url: str,
    endpoint: str,
    test_cases: list[dict[str, Any]],
    api_reachable: bool,
    timeout: int = 10,
) -> dict[str, Any]:
    """
    Execute a list of edge-case test definitions against a Flask prediction endpoint.
    If Flask is unreachable, records every test case honestly as BLOCKED.
    """
    results: list[dict[str, Any]] = []
    passed = 0
    failed = 0
    blocked = 0

    for case in test_cases:
        name = case["name"]
        description = case["description"]
        expected_status_codes = case["expected_status_codes"]
        expected_success = case["expected_success"]
        expected_behaviour = case["expected_behaviour"]

        if not api_reachable:
            blocked += 1
            results.append(
                {
                    "test_case_name": name,
                    "input_description": description,
                    "http_status_code": None,
                    "api_response": None,
                    "expected_behaviour": expected_behaviour,
                    "actual_behaviour": "Flask API is not reachable; test could not be executed.",
                    "status": "BLOCKED",
                }
            )
            continue

        if case.get("raw_bytes") is not None:
            resp = post_raw(
                base_url=base_url,
                endpoint=endpoint,
                raw_bytes=case["raw_bytes"],
                content_type=case.get("content_type", "application/json"),
                timeout=timeout,
            )
        else:
            resp = post_json(
                base_url=base_url,
                endpoint=endpoint,
                payload=case["payload"],
                timeout=timeout,
            )

        if not resp.get("reachable"):
            blocked += 1
            results.append(
                {
                    "test_case_name": name,
                    "input_description": description,
                    "http_status_code": None,
                    "api_response": None,
                    "expected_behaviour": expected_behaviour,
                    "actual_behaviour": f"Connection failed during request: {resp.get('error')}",
                    "status": "BLOCKED",
                }
            )
            continue

        status_code = resp.get("status_code")
        body = resp.get("body")
        actual_success = body.get("success") if isinstance(body, dict) else None

        status_ok = status_code in expected_status_codes
        success_ok = (actual_success is expected_success) if isinstance(body, dict) else (not expected_success)

        is_pass = status_ok and success_ok
        if is_pass:
            passed += 1
            status_label = "PASS"
        else:
            failed += 1
            status_label = "FAIL"

        results.append(
            {
                "test_case_name": name,
                "input_description": description,
                "http_status_code": status_code,
                "api_response": body,
                "expected_behaviour": expected_behaviour,
                "actual_behaviour": f"HTTP {status_code}, success={actual_success}",
                "status": status_label,
            }
        )

    return {
        "disease": disease_key,
        "display_name": display_name,
        "endpoint": endpoint,
        "total_tests": len(test_cases),
        "passed": passed,
        "failed": failed,
        "blocked": blocked,
        "overall_status": (
            "BLOCKED" if blocked > 0 and passed == 0 and failed == 0
            else ("PASS" if failed == 0 and blocked == 0 else "FAIL")
        ),
        "cases": results,
    }
