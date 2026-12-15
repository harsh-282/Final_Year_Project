"""
Model loader and preprocessing alignment utilities for Week 7 validation.
Loads ONLY the original models for Diabetes (768), Heart Disease (303), and CKD (400).
"""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


WEEK7_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = WEEK7_DIR.parent.parent.parent
CONFIG_PATH = WEEK7_DIR / "config" / "api_test_config.json"


def load_config() -> dict[str, Any]:
    """Load the Week 7 API and model validation configuration."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_metadata(disease_key: str) -> dict[str, Any]:
    """Load the saved model metadata JSON for a disease."""
    cfg = load_config()
    meta_rel = cfg["diseases"][disease_key]["metadata_path"]
    meta_path = PROJECT_ROOT / meta_rel
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_saved_model(disease_key: str) -> tuple[Any, Path]:
    """Load the primary saved final .joblib model artifact."""
    cfg = load_config()
    rel_path = cfg["diseases"][disease_key]["saved_model_path"]
    full_path = PROJECT_ROOT / rel_path
    if not full_path.exists():
        raise FileNotFoundError(f"Saved model not found: {full_path}")
    return joblib.load(full_path), full_path


def load_direct_model(disease_key: str) -> tuple[Any, Path]:
    """
    Load the original training/tuning pipeline .joblib artifact for direct Python comparison.
    """
    cfg = load_config()
    rel_path = cfg["diseases"][disease_key]["backup_model_path"]
    full_path = PROJECT_ROOT / rel_path
    if not full_path.exists():
        raise FileNotFoundError(f"Direct pipeline model not found: {full_path}")
    return joblib.load(full_path), full_path


def prepare_input_dataframe(disease_key: str, raw_input: dict[str, Any]) -> pd.DataFrame:
    """
    Prepare a single-row DataFrame matching the exact training preprocessing
    and feature order for the given disease.
    """
    cfg = load_config()
    disease_cfg = cfg["diseases"][disease_key]
    feature_order = disease_cfg["feature_order"]

    row: dict[str, Any] = {}
    if disease_key == "diabetes":
        zero_cols = set(disease_cfg.get("zero_as_missing_columns", []))
        for feat in feature_order:
            val = float(raw_input[feat])
            row[feat] = np.nan if (feat in zero_cols and val == 0) else val
    elif disease_key == "heart_disease":
        for feat in feature_order:
            row[feat] = float(raw_input[feat])
    elif disease_key == "ckd":
        numeric_cols = {
            "age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
            "sod", "pot", "hemo", "pcv", "wc", "rc",
        }
        for feat in feature_order:
            val = raw_input[feat]
            if feat in numeric_cols:
                row[feat] = float(val) if val is not None else np.nan
            else:
                row[feat] = str(val).strip().lower() if val is not None else np.nan
    else:
        raise ValueError(f"Unsupported disease key: {disease_key}")

    return pd.DataFrame([row], columns=feature_order)


def predict_with_model(
    model: Any, disease_key: str, raw_input: dict[str, Any]
) -> dict[str, Any]:
    """Run predict() and predict_proba() on a prepared single-row DataFrame."""
    df = prepare_input_dataframe(disease_key, raw_input)
    pred_class = int(model.predict(df)[0])
    probs = model.predict_proba(df)[0]
    return {
        "prediction": pred_class,
        "prob_negative": float(probs[0]),
        "prob_positive": float(probs[1]),
    }
