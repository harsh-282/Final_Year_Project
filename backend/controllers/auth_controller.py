"""
Controller for User Authentication (Email + 6-digit OTP, Google Sign-In,
Forgot Password) and Email Subscription.
"""

from datetime import datetime, timedelta, timezone
import json
import re
import secrets
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from flask import jsonify
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from werkzeug.security import check_password_hash, generate_password_hash

from config import Config
from database.mongodb import (
    delete_otp_record,
    get_otp_record,
    get_user_by_email,
    save_otp_record,
    save_subscriber,
    upsert_user,
)
from utils.mailer import send_otp_email, send_subscribe_email
from utils.response import build_error_response

EMAIL_REGEX = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")
OTP_EXPIRY_MINUTES = 10
TOKEN_MAX_AGE_SECONDS = 60 * 60 * 24 * 7  # 7 days


def _get_serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(Config.AUTH_SECRET, salt="cds-auth-token")


def _issue_token(user: dict) -> str:
    return _get_serializer().dumps(
        {
            "email": user["email"],
            "name": user.get("name", ""),
            "auth_provider": user.get("auth_provider", "email"),
        }
    )


def _public_user(user: dict) -> dict:
    return {
        "email": user["email"],
        "name": user.get("name") or user["email"].split("@")[0],
        "auth_provider": user.get("auth_provider", "email"),
        "is_verified": bool(user.get("is_verified", True)),
    }


def _normalize_email(raw_email) -> str | None:
    if not isinstance(raw_email, str):
        return None
    email = raw_email.strip().lower()
    if not EMAIL_REGEX.match(email):
        return None
    return email


def _generate_six_digit_otp() -> str:
    return f"{secrets.randbelow(900000) + 100000}"


def signup_send_otp(payload):
    """Validate sign-up details and email a 6-digit verification OTP."""
    if not isinstance(payload, dict):
        return build_error_response("Request body must be a valid JSON object.", 400)

    name = str(payload.get("name", "")).strip()
    email = _normalize_email(payload.get("email"))
    password = str(payload.get("password", ""))

    if len(name) < 2:
        return build_error_response("Full name must be at least 2 characters.", 400)
    if not email:
        return build_error_response("Please enter a valid email address.", 400)
    if len(password) < 6:
        return build_error_response("Password must be at least 6 characters.", 400)

    existing = get_user_by_email(email)
    if existing and existing.get("is_verified"):
        return build_error_response(
            "An account with this email already exists. Please sign in instead.", 409
        )

    otp_code = _generate_six_digit_otp()
    expires_at = (
        datetime.now(timezone.utc) + timedelta(minutes=OTP_EXPIRY_MINUTES)
    ).isoformat()

    save_otp_record(
        email=email,
        purpose="signup",
        otp_payload={
            "code_hash": generate_password_hash(otp_code),
            "expires_at": expires_at,
            "pending_name": name,
            "pending_password_hash": generate_password_hash(password),
        },
    )

    sent, mail_msg = send_otp_email(email, otp_code, purpose="signup")
    if not sent:
        return build_error_response(mail_msg, 502)

    return (
        jsonify(
            {
                "success": True,
                "message": f"6-digit verification code sent to {email}.",
                "email": email,
                "expires_in_minutes": OTP_EXPIRY_MINUTES,
            }
        ),
        200,
    )


def signup_verify_otp(payload):
    """Verify the 6-digit sign-up OTP and create the verified user."""
    if not isinstance(payload, dict):
        return build_error_response("Request body must be a valid JSON object.", 400)

    email = _normalize_email(payload.get("email"))
    otp_code = str(payload.get("otp", "")).strip()

    if not email:
        return build_error_response("Please enter a valid email address.", 400)
    if not re.fullmatch(r"\d{6}", otp_code):
        return build_error_response("Verification code must be a 6-digit number.", 400)

    record = get_otp_record(email, "signup")
    if not record:
        return build_error_response(
            "No pending verification code found. Please request a new code.", 400
        )

    expires_at = datetime.fromisoformat(record["expires_at"])
    if datetime.now(timezone.utc) > expires_at:
        delete_otp_record(email, "signup")
        return build_error_response(
            "Verification code has expired. Please request a new code.", 400
        )

    if not check_password_hash(record["code_hash"], otp_code):
        return build_error_response("Invalid 6-digit verification code.", 400)

    user = upsert_user(
        {
            "email": email,
            "name": record["pending_name"],
            "password_hash": record["pending_password_hash"],
            "auth_provider": "email",
            "is_verified": True,
        }
    )
    delete_otp_record(email, "signup")

    token = _issue_token(user)
    return (
        jsonify(
            {
                "success": True,
                "message": "Email verified and account created successfully.",
                "token": token,
                "user": _public_user(user),
            }
        ),
        201,
    )


def signin_with_email(payload):
    """Authenticate an existing email/password user."""
    if not isinstance(payload, dict):
        return build_error_response("Request body must be a valid JSON object.", 400)

    email = _normalize_email(payload.get("email"))
    password = str(payload.get("password", ""))

    if not email or not password:
        return build_error_response("Email and password are required.", 400)

    user = get_user_by_email(email)
    if not user:
        return build_error_response("Invalid email or password.", 401)

    if not user.get("password_hash"):
        return build_error_response(
            "This account uses Google Sign-In. Please click Continue with Google.",
            400,
        )

    if not check_password_hash(user["password_hash"], password):
        return build_error_response("Invalid email or password.", 401)

    if not user.get("is_verified", True):
        return build_error_response("Please verify your email before signing in.", 403)

    token = _issue_token(user)
    return (
        jsonify(
            {
                "success": True,
                "message": "Signed in successfully.",
                "token": token,
                "user": _public_user(user),
            }
        ),
        200,
    )


def continue_with_google(payload):
    """
    Handle Continue with Google:
    - Verifies Google ID token (`credential`) via Google's tokeninfo endpoint when provided.
    - Supports direct email/name payload when GOOGLE_CLIENT_ID is not configured locally.
    """
    if not isinstance(payload, dict):
        return build_error_response("Request body must be a valid JSON object.", 400)

    credential = str(payload.get("credential", "")).strip()
    email = None
    name = ""
    google_sub = None

    if credential:
        try:
            query = urlencode({"id_token": credential})
            with urlopen(
                f"https://oauth2.googleapis.com/tokeninfo?{query}", timeout=8
            ) as resp:
                token_info = json.loads(resp.read().decode("utf-8"))
        except (URLError, ValueError):
            return build_error_response("Failed to verify Google token.", 401)

        if Config.GOOGLE_CLIENT_ID and token_info.get("aud") != Config.GOOGLE_CLIENT_ID:
            return build_error_response("Google token audience mismatch.", 401)

        email = _normalize_email(token_info.get("email"))
        name = str(token_info.get("name", "")).strip()
        google_sub = token_info.get("sub")
    else:
        if Config.GOOGLE_CLIENT_ID:
            return build_error_response("Google ID token credential is required.", 400)
        email = _normalize_email(payload.get("email"))
        name = str(payload.get("name", "")).strip()

    if not email:
        return build_error_response("A valid Google email address is required.", 400)

    existing = get_user_by_email(email)
    user_doc = {
        "email": email,
        "name": name or (existing.get("name") if existing else email.split("@")[0]),
        "auth_provider": "google",
        "is_verified": True,
    }
    if google_sub:
        user_doc["google_sub"] = google_sub
    if existing and existing.get("password_hash"):
        user_doc["password_hash"] = existing["password_hash"]

    user = upsert_user(user_doc)
    token = _issue_token(user)
    return (
        jsonify(
            {
                "success": True,
                "message": "Signed in with Google successfully.",
                "token": token,
                "user": _public_user(user),
            }
        ),
        200,
    )


def forgot_password_send_otp(payload):
    """Send a 6-digit password reset OTP to an existing user's email."""
    if not isinstance(payload, dict):
        return build_error_response("Request body must be a valid JSON object.", 400)

    email = _normalize_email(payload.get("email"))
    if not email:
        return build_error_response("Please enter a valid email address.", 400)

    user = get_user_by_email(email)
    if not user:
        return build_error_response(
            "No account found with this email address.", 404
        )

    otp_code = _generate_six_digit_otp()
    expires_at = (
        datetime.now(timezone.utc) + timedelta(minutes=OTP_EXPIRY_MINUTES)
    ).isoformat()

    save_otp_record(
        email=email,
        purpose="reset",
        otp_payload={
            "code_hash": generate_password_hash(otp_code),
            "expires_at": expires_at,
        },
    )

    sent, mail_msg = send_otp_email(email, otp_code, purpose="reset")
    if not sent:
        return build_error_response(mail_msg, 502)

    return (
        jsonify(
            {
                "success": True,
                "message": f"6-digit password reset code sent to {email}.",
                "email": email,
                "expires_in_minutes": OTP_EXPIRY_MINUTES,
            }
        ),
        200,
    )


def forgot_password_reset(payload):
    """Verify the 6-digit reset OTP and update the user's password."""
    if not isinstance(payload, dict):
        return build_error_response("Request body must be a valid JSON object.", 400)

    email = _normalize_email(payload.get("email"))
    otp_code = str(payload.get("otp", "")).strip()
    new_password = str(payload.get("new_password", ""))

    if not email:
        return build_error_response("Please enter a valid email address.", 400)
    if not re.fullmatch(r"\d{6}", otp_code):
        return build_error_response("Verification code must be a 6-digit number.", 400)
    if len(new_password) < 6:
        return build_error_response(
            "New password must be at least 6 characters.", 400
        )

    record = get_otp_record(email, "reset")
    if not record:
        return build_error_response(
            "No password reset code found. Please request a new code.", 400
        )

    expires_at = datetime.fromisoformat(record["expires_at"])
    if datetime.now(timezone.utc) > expires_at:
        delete_otp_record(email, "reset")
        return build_error_response(
            "Verification code has expired. Please request a new code.", 400
        )

    if not check_password_hash(record["code_hash"], otp_code):
        return build_error_response("Invalid 6-digit verification code.", 400)

    user = get_user_by_email(email)
    if not user:
        return build_error_response("Account not found.", 404)

    upsert_user(
        {
            "email": email,
            "name": user.get("name", email.split("@")[0]),
            "password_hash": generate_password_hash(new_password),
            "auth_provider": user.get("auth_provider", "email"),
            "is_verified": True,
        }
    )
    delete_otp_record(email, "reset")

    return (
        jsonify(
            {
                "success": True,
                "message": "Password updated successfully. You can now sign in.",
            }
        ),
        200,
    )


def get_current_user(auth_header: str | None):
    """Validate Bearer token and return current user profile."""
    if not auth_header or not auth_header.startswith("Bearer "):
        return build_error_response("Missing or invalid authorization token.", 401)

    token = auth_header.split(" ", 1)[1].strip()
    try:
        data = _get_serializer().loads(token, max_age=TOKEN_MAX_AGE_SECONDS)
    except SignatureExpired:
        return build_error_response("Session expired. Please sign in again.", 401)
    except BadSignature:
        return build_error_response("Invalid session token.", 401)

    user = get_user_by_email(data["email"])
    if not user:
        return build_error_response("User account not found.", 404)

    return jsonify({"success": True, "user": _public_user(user)}), 200


def subscribe_email(payload):
    """Save subscriber email and send confirmation email."""
    if not isinstance(payload, dict):
        return build_error_response("Request body must be a valid JSON object.", 400)

    email = _normalize_email(payload.get("email"))
    if not email:
        return build_error_response("Please enter a valid email address.", 400)

    save_subscriber(email)
    sent, mail_msg = send_subscribe_email(email)
    if not sent:
        return build_error_response(
            f"Saved subscription, but email delivery failed: {mail_msg}", 502
        )

    return (
        jsonify(
            {
                "success": True,
                "message": f"Subscribed! Confirmation email sent to {email}.",
                "email": email,
            }
        ),
        200,
    )
