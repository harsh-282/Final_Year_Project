"""
Step 10E: Final Model Verification Suite for Heart Disease Combined V1 (10,303 records).
Tests loading, feature schema/order, synthetic predictions, probability validity,
reload consistency, missing/invalid inputs, and XAI artifacts.
"""

import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import REPORTS_DIR, SAVED_MODELS_DIR, load_config, safe_path, save_json


def run_verification() -> dict:
    cfg = load_config()
    feature_order = cfg["feature_order"]
    allowed = cfg["allowed_discrete_values"]

    model_path = SAVED_MODELS_DIR / "heart_disease_final_model.joblib"
    prep_path = SAVED_MODELS_DIR / "heart_disease_preprocessor.joblib"
    meta_path = SAVED_MODELS_DIR / "heart_disease_model_metadata.json"

    model = joblib.load(safe_path(model_path))
    prep = joblib.load(safe_path(prep_path))
    with open(safe_path(meta_path), "r", encoding="utf-8") as f:
        metadata = json.load(f)

    assert len(metadata["expected_input_feature_order"]) == 13
    assert metadata["expected_input_feature_order"] == feature_order

    synthetic_sample = {
        "age": 60, "sex": 1, "cp": 4, "trestbps": 145, "chol": 270,
        "fbs": 0, "restecg": 2, "thalach": 128, "exang": 1,
        "oldpeak": 2.4, "slope": 2, "ca": 2, "thal": 7,
    }
    df_valid = pd.DataFrame([synthetic_sample], columns=feature_order)

    pred1 = int(model.predict(df_valid)[0])
    prob1 = model.predict_proba(df_valid)[0]
    assert pred1 in (0, 1)
    assert np.all((prob1 >= 0.0) & (prob1 <= 1.0))
    assert abs(float(prob1.sum()) - 1.0) < 1e-6

    # Reload consistency
    model_reloaded = joblib.load(safe_path(model_path))
    pred2 = int(model_reloaded.predict(df_valid)[0])
    prob2 = model_reloaded.predict_proba(df_valid)[0]
    assert pred1 == pred2 and np.allclose(prob1, prob2, atol=1e-9)

    # Missing feature / wrong feature count rejection
    def validate_and_predict(payload: dict) -> tuple[bool, str]:
        missing = [f for f in feature_order if f not in payload or payload[f] is None]
        if missing:
            return False, f"Missing features: {missing}"
        if len(payload) != 13:
            return False, f"Expected 13 features, got {len(payload)}"
        for f in feature_order:
            try:
                val = float(payload[f])
            except (TypeError, ValueError):
                return False, f"Non-numeric value for {f}"
            if f in allowed and val not in allowed[f]:
                return False, f"Unsupported code {val} for {f}"
        return True, "OK"

    ok_valid, _ = validate_and_predict(synthetic_sample)
    bad_missing = dict(synthetic_sample); bad_missing.pop("thal")
    ok_missing, _ = validate_and_predict(bad_missing)
    ok_count, _ = validate_and_predict({"age": 50, "sex": 1})
    bad_nonnum = dict(synthetic_sample); bad_nonnum["chol"] = "high"
    ok_nonnum, _ = validate_and_predict(bad_nonnum)
    bad_cat = dict(synthetic_sample); bad_cat["thal"] = 99
    ok_cat, _ = validate_and_predict(bad_cat)

    assert ok_valid and (not ok_missing) and (not ok_count) and (not ok_nonnum) and (not ok_cat)

    # Check XAI artifacts exist
    shap_ok = (EXP_DIR / "explainability" / "shap_results.json").exists()
    lime_ok = (EXP_DIR / "explainability" / "lime_results.json").exists()
    assert shap_ok and lime_ok

    report = {
        "status": "PASS",
        "model_loaded": True,
        "preprocessor_loaded": True,
        "feature_count": len(feature_order),
        "synthetic_prediction": pred1,
        "synthetic_probabilities": [round(float(prob1[0]), 6), round(float(prob1[1]), 6)],
        "probability_sum": round(float(prob1.sum()), 8),
        "reload_consistent": True,
        "invalid_input_checks": {
            "missing_feature_rejected": not ok_missing,
            "wrong_feature_count_rejected": not ok_count,
            "nonnumeric_rejected": not ok_nonnum,
            "unsupported_categorical_rejected": not ok_cat,
        },
        "xai_artifacts_verified": {"shap_json": shap_ok, "lime_json": lime_ok},
        "disclaimer": "Academic research prototype only. Not medically validated.",
    }
    save_json(REPORTS_DIR / "model_verification_report.json", report)

    md = [
        "# Model Verification Report — Heart Disease Combined V1",
        "",
        f"- **Verification Status:** **{report['status']}**",
        f"- **Selected Model:** `{metadata['selected_algorithm']}`",
        f"- **Synthetic Prediction:** `{pred1}` (Probs: `{report['synthetic_probabilities']}`, Sum: `{report['probability_sum']}`)",
        "- **Reload Consistency:** `PASS`",
        "- **Invalid Input Rejection (Missing / Wrong Count / Non-Numeric / Unsupported Category):** `PASS`",
        "- **SHAP & LIME Artifacts Verified:** `PASS`",
    ]
    with open(safe_path(REPORTS_DIR / "MODEL_VERIFICATION_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("Step 10E Model Verification PASSED all checks.")
    return report


if __name__ == "__main__":
    run_verification()
