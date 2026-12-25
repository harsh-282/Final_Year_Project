"""
Clinical AI Assistant routes.
"""

from flask import Blueprint, request
from controllers.assistant_controller import chat_with_assistant

assistant_bp = Blueprint("assistant", __name__, url_prefix="/api")


@assistant_bp.route("/assistant/chat", methods=["POST"])
def route_assistant_chat():
    return chat_with_assistant(request.get_json(silent=True))
