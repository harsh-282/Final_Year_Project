"""
Non-blocking XAI helper wrapper for Flask disease controllers.

Uses Member 1's `machine_learning/shared/xai/explanation_helpers.py` when
available and gracefully falls back if optional CSV background datasets are
absent on disk.
"""

from pathlib import Path
import sys

from config import PROJECT_ROOT

ML_ROOT = Path(PROJECT_ROOT) / "machine_learning"
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))


def compute_local_explanation(
    disease_key: str,
    features: dict,
    method: str = "SHAP",
    top_k: int = 6,
) -> dict | None:
    """
    Compute local SHAP/LIME feature contributions using shared XAI helpers.
    Returns the standardized `explanation` dict, or None if unavailable.
    """
    try:
        from shared.xai.explanation_helpers import generate_explanation

        xai_result = generate_explanation(
            disease_key,
            features,
            method=method,
            top_k=top_k,
        )
        return xai_result.get("explanation")
    except Exception:
        return None
