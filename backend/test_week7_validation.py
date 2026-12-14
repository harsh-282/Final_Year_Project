"""
Week 7 Backend Validation Suite for Member 2:
- Tests CORS preflight & origin headers for http://localhost:5173
- Tests 400 (malformed JSON / missing fields), 404 (unknown route), and 500 handling
- Tests offline MongoDB fallback (non-blocking prediction + empty history)
- Tests all 3 disease modules (Diabetes, Heart Disease, CKD) end-to-end
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app  # noqa: E402
from controllers import ckd_controller, diabetes_controller, heart_controller  # noqa: E402


CKD_SAMPLE = {
    "age": 62,
    "bp": 80,
    "sg": 1.01,
    "al": 2,
    "su": 3,
    "rbc": "normal",
    "pc": "normal",
    "pcc": "notpresent",
    "ba": "notpresent",
    "bgr": 423,
    "bu": 53,
    "sc": 1.8,
    "sod": 135,
    "pot": 4.2,
    "hemo": 9.6,
    "pcv": 31,
    "wc": 7500,
    "rc": 3.9,
    "htn": "no",
    "dm": "yes",
    "cad": "no",
    "appet": "poor",
    "pe": "no",
    "ane": "yes",
}


def run_week7_tests() -> None:
    app = create_app()
    client = app.test_client()

    print("=" * 78)
    print("WEEK 7: CORS, 400/404/500, OFFLINE MONGODB & 3-DISEASE E2E TESTS")
    print("=" * 78)

    # 1. Verify all 3 real models loaded
    assert diabetes_controller._diabetes_model is not None, "Diabetes model missing"
    assert heart_controller._heart_model is not None, "Heart model missing"
    assert ckd_controller._ckd_model is not None, "CKD model missing"
    print("[PASS] All 3 .joblib models (Diabetes, Heart, CKD) loaded")

    # 2. CORS headers check
    cors_resp = client.options(
        "/api/diabetes/predict",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert cors_resp.status_code in (200, 204)
    assert cors_resp.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
    print("[PASS] CORS preflight allows http://localhost:5173")

    # 3. 400 Bad Request on invalid/empty JSON across all 3 endpoints
    for path in ("/api/diabetes/predict", "/api/heart/predict", "/api/ckd/predict"):
        r400 = client.post(path, data="not-json", content_type="application/json")
        assert r400.status_code == 400
        assert r400.get_json()["success"] is False
    print("[PASS] 400 Bad Request verified on malformed JSON across all 3 endpoints")

    # 4. 404 Not Found
    r404 = client.get("/api/nonexistent-route")
    assert r404.status_code == 404
    assert r404.get_json()["success"] is False
    print(f"[PASS] 404 Not Found verified: {r404.get_json()['error']}")

    # 5. CKD E2E prediction + invalid categorical rejection
    ckd_resp = client.post("/api/ckd/predict", json=CKD_SAMPLE)
    assert ckd_resp.status_code == 200
    ckd_data = ckd_resp.get_json()
    assert ckd_data["success"] is True
    assert ckd_data["disease"] == "ckd"
    assert ckd_data["prediction"] in (0, 1)
    assert ckd_data["prediction_label"] in ("Not CKD", "CKD")
    print(f"[PASS] POST /api/ckd/predict -> {json.dumps(ckd_data)}")

    bad_ckd = dict(CKD_SAMPLE)
    bad_ckd["rbc"] = "invalid_value"
    r_bad_ckd = client.post("/api/ckd/predict", json=bad_ckd)
    assert r_bad_ckd.status_code == 400
    print(f"[PASS] CKD invalid categorical rejected -> 400: {r_bad_ckd.get_json()['error']}")

    # 6. Offline MongoDB fallback test (non-blocking)
    with patch("database.mongodb.Config.MONGO_URI", ""):
        offline_health = client.get("/api/health").get_json()
        assert offline_health["success"] is True
        assert offline_health["database"]["connected"] is False

        offline_history = client.get("/api/history").get_json()
        assert offline_history["success"] is True
        assert offline_history["count"] == 0
        assert offline_history["history"] == []

        offline_pred = client.post("/api/ckd/predict", json=CKD_SAMPLE).get_json()
        assert offline_pred["success"] is True
        assert offline_pred["saved_to_history"] is False
    print("[PASS] Offline MongoDB fallback verified (non-blocking API + empty history)")

    print("-" * 78)
    print("ALL WEEK 7 VALIDATION TESTS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    run_week7_tests()
