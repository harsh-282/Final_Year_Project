"""
Integration tests for `POST /api/assistant/chat`.
"""

import sys
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app  # noqa: E402


def run_assistant_tests() -> None:
    app = create_app()
    client = app.test_client()

    print("=" * 78)
    print("CLINICAL AI ASSISTANT API TESTS")
    print("=" * 78)

    with patch("database.mongodb.Config.MONGO_URI", ""):
        r_empty = client.post("/api/assistant/chat", json={"message": "   "})
        assert r_empty.status_code == 400
        print("[PASS] Empty message rejected -> 400")

        for topic, expected_kw in [
            ("Explain Diabetes PIMA features", "Glucose"),
            ("How does Heart Disease model work?", "Cleveland"),
            ("What are the 24 CKD predictors?", "Soft Voting"),
            ("How does SHAP work?", "SHAP"),
        ]:
            resp = client.post(
                "/api/assistant/chat", json={"message": topic, "page": "/"}
            )
            assert resp.status_code == 200
            data = resp.get_json()
            assert data["success"] is True
            assert expected_kw in data["reply"]
            print(f"[PASS] Assistant answered '{topic}' ({data['source']})")

    print("-" * 78)
    print("ALL ASSISTANT TESTS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    run_assistant_tests()
