"""
Authentication and Email Subscription routes.
"""

from flask import Blueprint, request
from controllers.auth_controller import (
    continue_with_google,
    forgot_password_reset,
    forgot_password_send_otp,
    get_current_user,
    signin_with_email,
    signup_send_otp,
    signup_verify_otp,
    subscribe_email,
)

auth_bp = Blueprint("auth", __name__, url_prefix="/api")


@auth_bp.route("/auth/signup/send-otp", methods=["POST"])
def route_signup_send_otp():
    return signup_send_otp(request.get_json(silent=True))


@auth_bp.route("/auth/signup/verify-otp", methods=["POST"])
def route_signup_verify_otp():
    return signup_verify_otp(request.get_json(silent=True))


@auth_bp.route("/auth/signin", methods=["POST"])
def route_signin():
    return signin_with_email(request.get_json(silent=True))


@auth_bp.route("/auth/google", methods=["POST"])
def route_google():
    return continue_with_google(request.get_json(silent=True))


@auth_bp.route("/auth/forgot-password/send-otp", methods=["POST"])
def route_forgot_send_otp():
    return forgot_password_send_otp(request.get_json(silent=True))


@auth_bp.route("/auth/forgot-password/reset", methods=["POST"])
def route_forgot_reset():
    return forgot_password_reset(request.get_json(silent=True))


@auth_bp.route("/auth/me", methods=["GET"])
def route_me():
    return get_current_user(request.headers.get("Authorization"))


@auth_bp.route("/subscribe", methods=["POST"])
def route_subscribe():
    return subscribe_email(request.get_json(silent=True))
