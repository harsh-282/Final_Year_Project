"""
Backend integration tests for the Diabetes prediction endpoint and Flask health check.
Uses synthetic (non-patient) test payloads only.
"""

import json
import sys
from pathlib import Path

# Ensure backend/ is importable regardless of current working directory
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app  # noqa: E402
from controllers import diabetes_controller  # noqa: E402


def run_tests() -> None:
    app = create_app()
    client = app.test_client()

    print("=" * 78)
    print("STEP 11: FLASK BACKEND INTEGRATION TESTS (DIABETES MODULE)")
    print("=" * 78)

    # 1. Verify final model loaded once at startup
    assert diabetes_controller._diabetes_model is not None, "Diabetes model did not load!"
    print("[PASS] Diabetes final model loaded in controller cache")

    # 2. Test GET /api/health
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    health_data = health_resp.get_json()
    assert health_data["success"] is True
    assert health_data["status"] == "ok"
    print(f"[PASS] GET /api/health -> 200 OK (db connected: {health_data['database']['connected']})")

    # 3. Test valid synthetic inputs on POST /api/diabetes/predict
    synthetic_cases = [
        (
            "Synthetic Low-Risk Profile",
            {
                "Pregnancies": 1,
                "Glucose": 92,
                "BloodPressure": 68,
                "SkinThickness": 22,
                "Insulin": 85,
                "BMI": 23.5,
                "DiabetesPedigreeFunction": 0.25,
                "Age": 24,
            },
        ),
        (
            "Synthetic High-Risk Profile",
            {
                "Pregnancies": 6,
                "Glucose": 178,
                "BloodPressure": 84,
                "SkinThickness": 35,
                "Insulin": 210,
                "BMI": 38.4,
                "DiabetesPedigreeFunction": 0.85,
                "Age": 49,
            },
        ),
    ]

    for label, payload in synthetic_cases:
        resp = client.post("/api/diabetes/predict", json=payload)
        assert resp.status_code == 200, f"Unexpected status: {resp.status_code}"
        data = resp.get_json()
        assert data["success"] is True
        assert data["disease"] == "Diabetes"
        assert data["prediction"] in (0, 1)
        assert data["prediction_label"] in ("No Diabetes", "Diabetes")
        assert data["message"] == "Prediction generated successfully"

        probs = data["probability"]
        p0 = probs["no_diabetes"]
        p1 = probs["diabetes"]
        assert 0.0 <= p0 <= 1.0 and 0.0 <= p1 <= 1.0
        assert abs((p0 + p1) - 1.0) < 1e-3
        print(
            f"[PASS] POST /api/diabetes/predict ({label}) -> "
            f"{json.dumps(data)}"
        )

    # 4. Missing input feature
    missing_payload = dict(synthetic_cases[0][1])
    del missing_payload["Glucose"]
    missing_resp = client.post("/api/diabetes/predict", json=missing_payload)
    assert missing_resp.status_code == 400
    missing_data = missing_resp.get_json()
    assert missing_data["success"] is False
    print(f"[PASS] Missing feature rejected -> 400: {missing_data['error']}")

    # 5. Invalid non-numeric input
    bad_type_payload = dict(synthetic_cases[0][1])
    bad_type_payload["Glucose"] = "invalid_text"
    bad_resp = client.post("/api/diabetes/predict", json=bad_type_payload)
    assert bad_resp.status_code == 400
    bad_data = bad_resp.get_json()
    assert bad_data["success"] is False
    print(f"[PASS] Non-numeric input rejected -> 400: {bad_data['error']}")

    # 6. Negative input
    neg_payload = dict(synthetic_cases[0][1])
    neg_payload["BMI"] = -5
    neg_resp = client.post("/api/diabetes/predict", json=neg_payload)
    assert neg_resp.status_code == 400
    neg_data = neg_resp.get_json()
    assert neg_data["success"] is False
    print(f"[PASS] Negative input rejected -> 400: {neg_data['error']}")

    # 7. Verify Heart Disease & CKD placeholders remain intact
    heart_resp = client.post("/api/heart/predict", json={"age": 50})
    ckd_resp = client.post("/api/ckd/predict", json={"age": 50})
    assert heart_resp.status_code == 200 and heart_resp.get_json()["prediction"] is None
    assert ckd_resp.status_code == 200 and ckd_resp.get_json()["prediction"] is None
    print("[PASS] Heart Disease & CKD placeholder endpoints preserved")

    print("-" * 78)
    print("ALL BACKEND INTEGRATION TESTS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    run_tests()
