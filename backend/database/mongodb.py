"""
MongoDB Atlas connection and data access module using PyMongo.

Reads `MONGO_URI` from environment configuration. Does not hardcode credentials
and degrades gracefully so the application can run without a live database
connection during local frontend or ML module development.
"""

from datetime import datetime, timezone
from pymongo import MongoClient, DESCENDING
from pymongo.errors import PyMongoError, ConfigurationError

from config import Config

_client: MongoClient | None = None

# Collection names reserved for future clinical decision support integration
PREDICTIONS_COLLECTION = "predictions"
USERS_COLLECTION = "users"


def _get_client() -> MongoClient | None:
    """Create or return a cached PyMongo client if MONGO_URI is configured."""
    global _client
    if not Config.MONGO_URI:
        return None

    if _client is None:
        _client = MongoClient(
            Config.MONGO_URI,
            serverSelectionTimeoutMS=3000,
            connectTimeoutMS=3000,
        )
    return _client


def get_db():
    """
    Return the configured MongoDB database instance, or None if unavailable.
    """
    client = _get_client()
    if client is None:
        return None
    return client[Config.MONGO_DB_NAME]


def check_db_status() -> dict:
    """
    Check whether MongoDB is configured and reachable without raising errors.
    """
    if not Config.MONGO_URI:
        return {
            "configured": False,
            "connected": False,
            "database": Config.MONGO_DB_NAME,
            "message": "MONGO_URI environment variable is not set.",
        }

    try:
        client = _get_client()
        if client is None:
            return {
                "configured": False,
                "connected": False,
                "database": Config.MONGO_DB_NAME,
                "message": "MongoDB client could not be initialized.",
            }
        client.admin.command("ping")
        return {
            "configured": True,
            "connected": True,
            "database": Config.MONGO_DB_NAME,
            "message": "Connected to MongoDB.",
        }
    except (PyMongoError, ConfigurationError) as exc:
        return {
            "configured": True,
            "connected": False,
            "database": Config.MONGO_DB_NAME,
            "message": f"MongoDB connection unavailable: {type(exc).__name__}",
        }


def save_prediction_record(
    disease: str,
    input_features: dict,
    prediction_result: dict,
    user_id: str | None = None,
) -> str | None:
    """
    Persist a prediction event for future audit and history retrieval.

    Returns the inserted document ID as a string, or None if DB is unavailable.
    """
    db = get_db()
    if db is None:
        return None

    document = {
        "disease": disease,
        "user_id": user_id,
        "input_features": input_features,
        "prediction": prediction_result.get("prediction"),
        "probability": prediction_result.get("probability"),
        "model_name": prediction_result.get("model_name"),
        "explanation": prediction_result.get("explanation"),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    try:
        result = db[PREDICTIONS_COLLECTION].insert_one(document)
        return str(result.inserted_id)
    except (PyMongoError, ConfigurationError):
        return None


def get_prediction_history(disease: str | None = None, limit: int = 20) -> list[dict]:
    """
    Retrieve recent prediction records from MongoDB.

    Returns an empty list if MongoDB is not configured or unreachable.
    """
    db = get_db()
    if db is None:
        return []

    query = {"disease": disease} if disease else {}

    try:
        cursor = (
            db[PREDICTIONS_COLLECTION]
            .find(query)
            .sort("created_at", DESCENDING)
            .limit(max(1, min(limit, 100)))
        )
        records = []
        for doc in cursor:
            doc["_id"] = str(doc["_id"])
            records.append(doc)
        return records
    except (PyMongoError, ConfigurationError):
        return []
