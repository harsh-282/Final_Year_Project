"""
Flask application entrypoint for the Clinical Decision Support Framework.
"""

from flask import Flask
from flask_cors import CORS

from config import Config
from routes.common_routes import common_bp
from routes.auth_routes import auth_bp
from routes.assistant_routes import assistant_bp
from routes.heart_routes import heart_bp
from routes.diabetes_routes import diabetes_bp
from routes.ckd_routes import ckd_bp
from utils.response import build_error_response


def create_app() -> Flask:
    """Create and configure the modular Flask application."""
    app = Flask(__name__)
    app.config.from_object(Config)

    # Enable CORS for the React frontend
    CORS(app, resources={r"/api/*": {"origins": Config.CORS_ORIGINS}})

    # Register common, auth, assistant, and independent disease blueprints
    app.register_blueprint(common_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(assistant_bp)
    app.register_blueprint(heart_bp)
    app.register_blueprint(diabetes_bp)
    app.register_blueprint(ckd_bp)

    @app.errorhandler(404)
    def not_found(_error):
        return build_error_response("Requested API endpoint not found.", 404)

    @app.errorhandler(405)
    def method_not_allowed(_error):
        return build_error_response("HTTP method not allowed on this endpoint.", 405)

    @app.errorhandler(500)
    def internal_error(_error):
        return build_error_response("Internal server error.", 500)

    return app


app = create_app()


if __name__ == "__main__":
    import os
    from database.mongodb import check_db_status

    # Log MongoDB status once in the active server process without blocking startup
    if not Config.FLASK_DEBUG or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        db_status = check_db_status()
        print(f"[MongoDB] {db_status['message']} (db={db_status['database']})", flush=True)
    app.run(host="0.0.0.0", port=Config.FLASK_PORT, debug=Config.FLASK_DEBUG)
