"""
Application configuration loader.

Reads environment variables from `.env` (if present) without hardcoding
sensitive credentials such as MongoDB connection strings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Resolve backend/ and project root directories so .env works from either location
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

# Load project root .env first, then allow backend/.env to override if present
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BACKEND_DIR / ".env", override=True)


class Config:
    """Centralized configuration values for the Flask backend."""

    FLASK_ENV = os.getenv("FLASK_ENV", "development")
    FLASK_DEBUG = os.getenv("FLASK_DEBUG", "True").lower() in ("true", "1", "yes")
    FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))

    # Comma-separated list of allowed frontend origins for CORS
    CORS_ORIGINS = [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
        if origin.strip()
    ]

    # MongoDB Atlas connection URI (must be supplied via environment variable)
    MONGO_URI = os.getenv("MONGO_URI", "").strip()
    MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "clinical_decision_support").strip()
