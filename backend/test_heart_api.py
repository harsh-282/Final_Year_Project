"""
Backend integration tests for the Heart Disease prediction endpoint,
MongoDB persistence, and prediction history retrieval.
Uses synthetic (non-patient) test payloads only.
"""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app  # noqa: E402
from controllers import heart_controller  # noqa: E402


class _MockHeartModel:
    """Fallback mock model used only when heart_model.joblib is absent locally."""

    def predict(self, input_df):
        cp = float(input_df["cp"].iloc[0])
        return np.array([1 if cp == 4 else 0])

    def predict_proba(self, input_df):
        cp = float(input_df["cp"].iloc[0])
        if cp == 4:
            return np.array([[0.15, 0.85]])
        return np.array([[0.88, 0.12]])


def run_tests() -> None:
    app = create_app()
    client = app.test_client()

    print("=" * 78)
    print("WEEK 4: FLASK BACKEND INTEGRATION TESTS (HEART DISEASE + HISTORY)")
    print("=" * 78)

    using_mock_model = heart_controller._heart_model is None
    if using_mock_model:
        print(
            "[INFO] Real heart_model.joblib not found on disk. "
            "Running controller/API tests with temporary mock model."
        )
        heart_controller._heart_model = _MockHeartModel()
        heart_controller._model_load_failed = False
    else:
        print("[PASS] Heart Disease model loaded from .joblib artifact in controller cache")

    synthetic_cases = [
        (
            "Synthetic Low-Risk Profile",
            {
                "age": 41,
                "sex": 0,
                "cp": 2,
                "trestbps": 120,
                "chol": 195,
                "fbs": 0,
                "restecg": 0,
                "thalach": 175,
                "exang": 0,
                "oldpeak": 0.2,
                "slope": 1,
                "ca": 0,
                "thal": 3,
            },
        ),
        (
            "Synthetic High-Risk Profile",
            {
                "age": 62,
                "sex": 1,
                "cp": 4,
                "trestbps": 148,
                "chol": 270,
                "fbs": 0,
                "restecg": 2,
                "thalach": 125,
                "exang": 1,
                "oldpeak": 2.4,
                "slope": 2,
                "ca": 2,
                "thal": 7,
            },
        ),
    ]

    for label, payload in synthetic_cases:
        resp = client.post("/api/heart/predict", json=payload)
        assert resp.status_code == 200, f"Unexpected status: {resp.status_code}"
        data = resp.get_json()
        assert data["success"] is True
        assert data["disease"] == "heart_disease"
        assert data["prediction"] in (0, 1)
        assert data["prediction_label"] in ("No Heart Disease", "Heart Disease")
        assert "model_name" in data
        assert "explanation" in data
        assert "saved_to_history" in data

        probs = data["probability"]
        p0 = probs["no_heart_disease"]
        p1 = probs["heart_disease"]
        assert 0.0 <= p0 <= 1.0 and 0.0 <= p1 <= 1.0
        assert abs((p0 + p1) - 1.0) < 1e-3
        print(f"[PASS] POST /api/heart/predict ({label}) -> {json.dumps(data)}")

    # Missing input feature
    missing_payload = dict(synthetic_cases[0][1])
    del missing_payload["cp"]
    missing_resp = client.post("/api/heart/predict", json=missing_payload)
    assert missing_resp.status_code == 400
    assert missing_resp.get_json()["success"] is False
    print(f"[PASS] Missing feature rejected -> 400: {missing_resp.get_json()['error']}")

    # Invalid discrete code
    bad_code_payload = dict(synthetic_cases[0][1])
    bad_code_payload["thal"] = 99
    bad_code_resp = client.post("/api/heart/predict", json=bad_code_payload)
    assert bad_code_resp.status_code == 400
    assert bad_code_resp.get_json()["success"] is False
    print(f"[PASS] Invalid discrete code rejected -> 400: {bad_code_resp.get_json()['error']}")

    # Non-numeric input
    bad_type_payload = dict(synthetic_cases[0][1])
    bad_type_payload["age"] = "invalid_text"
    bad_resp = client.post("/api/heart/predict", json=bad_type_payload)
    assert bad_resp.status_code == 400
    assert bad_resp.get_json()["success"] is False
    print(f"[PASS] Non-numeric input rejected -> 400: {bad_resp.get_json()['error']}")

    # Verify save_prediction_record hook
    with patch(
        "controllers.heart_controller.save_prediction_record",
        return_value="mock_heart_id_123",
    ) as mock_save:
        hook_resp = client.post("/api/heart/predict", json=synthetic_cases[0][1])
        assert hook_resp.status_code == 200
        assert hook_resp.get_json()["saved_to_history"] is True
        mock_save.assert_called_once()
        call_kwargs = mock_save.call_args.kwargs
        assert call_kwargs["disease"] == "heart_disease"
        assert set(call_kwargs["input_features"].keys()) == set(
            heart_controller.DEFAULT_FEATURE_ORDER
        )
    print("[PASS] save_prediction_record() invoked with exact 13 Cleveland keys")

    # Verify GET /api/history?disease=heart_disease
    history_resp = client.get("/api/history?disease=heart_disease&limit=10")
    assert history_resp.status_code == 200
    history_data = history_resp.get_json()
    assert history_data["success"] is True
    assert isinstance(history_data["history"], list)
    print(
        f"[PASS] GET /api/history?disease=heart_disease -> 200 OK "
        f"(count: {history_data['count']}, db connected: {history_data['database']['connected']})"
    )

    print("-" * 78)
    if using_mock_model:
        print("HEART DISEASE INTEGRATION TESTS PASSED (WITH MOCKED .JOBLIB MODEL)")
    else:
        print("ALL HEART DISEASE INTEGRATION TESTS PASSED (WITH REAL .JOBLIB MODEL)")
    print("=" * 78)


if __name__ == "__main__":
    run_tests()
