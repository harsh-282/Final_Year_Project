"""
Backend tests for Sign-Up (6-digit OTP), Sign-In, Continue with Google,
Forgot Password (6-digit OTP), and Email Subscribe endpoints.
"""

import re
import sys
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import create_app  # noqa: E402


def run_auth_tests() -> None:
    app = create_app()
    client = app.test_client()

    sent_emails = []

    def fake_send_email(to_email, subject, html_body, text_body):
        sent_emails.append({"to": to_email, "subject": subject, "text": text_body})
        return True, "Mocked email sent"

    print("=" * 78)
    print("AUTH & SUBSCRIBE API INTEGRATION TESTS")
    print("=" * 78)

    test_email = "test_user_cds@example.com"

    with patch("utils.mailer.send_email", side_effect=fake_send_email), patch(
        "database.mongodb.Config.MONGO_URI", ""
    ):
        # 1. Sign Up -> Send 6-digit OTP
        r1 = client.post(
            "/api/auth/signup/send-otp",
            json={
                "name": "Test Clinician",
                "email": test_email,
                "password": "password123",
            },
        )
        assert r1.status_code == 200, r1.get_json()
        assert len(sent_emails) == 1
        otp_match = re.search(r"Verification Code:\s*(\d{6})", sent_emails[0]["text"])
        assert otp_match, "6-digit OTP not found in signup email"
        signup_otp = otp_match.group(1)
        print(f"[PASS] POST /api/auth/signup/send-otp -> 6-digit OTP: {signup_otp}")

        # 2. Verify invalid OTP rejected
        r_bad = client.post(
            "/api/auth/signup/verify-otp",
            json={"email": test_email, "otp": "000000" if signup_otp != "000000" else "111111"},
        )
        assert r_bad.status_code == 400
        print("[PASS] Invalid 6-digit OTP rejected -> 400")

        # 3. Verify valid 6-digit OTP -> Account created + token issued
        r2 = client.post(
            "/api/auth/signup/verify-otp",
            json={"email": test_email, "otp": signup_otp},
        )
        assert r2.status_code == 201, r2.get_json()
        token = r2.get_json()["token"]
        assert token
        print("[PASS] POST /api/auth/signup/verify-otp -> 201 Created + JWT/token")

        # 4. GET /api/auth/me
        r_me = client.get(
            "/api/auth/me", headers={"Authorization": f"Bearer {token}"}
        )
        assert r_me.status_code == 200
        assert r_me.get_json()["user"]["email"] == test_email
        print("[PASS] GET /api/auth/me -> 200 OK")

        # 5. Sign In with email & password
        r_signin = client.post(
            "/api/auth/signin",
            json={"email": test_email, "password": "password123"},
        )
        assert r_signin.status_code == 200
        print("[PASS] POST /api/auth/signin -> 200 OK")

        # 6. Forgot Password -> Send 6-digit OTP
        r_fp1 = client.post(
            "/api/auth/forgot-password/send-otp", json={"email": test_email}
        )
        assert r_fp1.status_code == 200
        reset_match = re.search(
            r"Verification Code:\s*(\d{6})", sent_emails[-1]["text"]
        )
        assert reset_match, "6-digit OTP not found in reset email"
        reset_otp = reset_match.group(1)
        print(f"[PASS] POST /api/auth/forgot-password/send-otp -> 6-digit OTP: {reset_otp}")

        # 7. Forgot Password -> Verify OTP & Reset
        r_fp2 = client.post(
            "/api/auth/forgot-password/reset",
            json={
                "email": test_email,
                "otp": reset_otp,
                "new_password": "newpassword456",
            },
        )
        assert r_fp2.status_code == 200
        print("[PASS] POST /api/auth/forgot-password/reset -> 200 OK")

        # 8. Sign In with new password
        r_signin2 = client.post(
            "/api/auth/signin",
            json={"email": test_email, "password": "newpassword456"},
        )
        assert r_signin2.status_code == 200
        print("[PASS] Sign In with updated password -> 200 OK")

        # 9. Continue with Google
        r_google = client.post(
            "/api/auth/google",
            json={"email": "google_user@gmail.com", "name": "Google Clinician"},
        )
        assert r_google.status_code == 200
        assert r_google.get_json()["user"]["auth_provider"] == "google"
        print("[PASS] POST /api/auth/google -> 200 OK")

        # 10. Subscribe
        r_sub = client.post(
            "/api/subscribe", json={"email": "subscriber@example.com"}
        )
        assert r_sub.status_code == 200
        assert sent_emails[-1]["to"] == "subscriber@example.com"
        print("[PASS] POST /api/subscribe -> 200 OK + confirmation email queued")

    print("-" * 78)
    print("ALL AUTH & SUBSCRIBE TESTS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    run_auth_tests()
