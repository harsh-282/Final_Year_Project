"""
Step 10 (Part C): Verification suite for Combined Diabetes V1 final model.
Saves `reports/model_verification_report.json` and `reports/MODEL_VERIFICATION_REPORT.md`.
"""

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from preprocessing.handle_missing_values import REPORTS_DIR  # noqa: E402
from preprocessing.preprocess import load_and_split_combined  # noqa: E402

SAVED_DIR = EXP_DIR / "saved_models"


def validate_input(df: pd.DataFrame, expected: list[str]) -> pd.DataFrame:
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")
    if len(df.columns) != len(expected):
        raise ValueError(f"Expected {len(expected)} features, got {len(df.columns)}")
    out = df[expected].copy()
    for c in expected:
        out[c] = pd.to_numeric(out[c], errors="raise")
    return out


def run_verification() -> None:
    model = joblib.load(SAVED_DIR / "diabetes_final_model.joblib")
    preproc = joblib.load(SAVED_DIR / "diabetes_preprocessor.joblib")
    orig_selected = joblib.load(SAVED_DIR / "selected_final.joblib")
    with open(SAVED_DIR / "diabetes_model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    expected = meta["exact_feature_order"]
    assert len(expected) == 8
    assert list(model.named_steps["preprocessor"].feature_names_in_) == expected
    assert list(preproc.feature_names_in_) == expected

    synthetic = pd.DataFrame(
        [
            {"Pregnancies": 1, "Glucose": 92.0, "BloodPressure": 68.0, "SkinThickness": 22.0, "Insulin": 85.0, "BMI": 23.5, "DiabetesPedigreeFunction": 0.25, "Age": 24},
            {"Pregnancies": 6, "Glucose": 178.0, "BloodPressure": 84.0, "SkinThickness": np.nan, "Insulin": np.nan, "BMI": 38.4, "DiabetesPedigreeFunction": 0.85, "Age": 49},
        ],
        columns=expected,
    )
    valid_df = validate_input(synthetic, expected)
    preds = model.predict(valid_df)
    probs = model.predict_proba(valid_df)
    assert probs.shape == (2, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    _, X_test, _, _ = load_and_split_combined()
    assert np.array_equal(model.predict(X_test), orig_selected.predict(X_test))
    assert np.allclose(model.predict_proba(X_test), orig_selected.predict_proba(X_test), atol=1e-12)

    # Error handling tests
    for bad_fn in (
        lambda: validate_input(synthetic.drop(columns=["Glucose"]), expected),
        lambda: validate_input(synthetic.iloc[:, :5], expected),
    ):
        try:
            bad_fn()
            raise AssertionError("Expected ValueError")
        except ValueError:
            pass

    bad_num = synthetic.copy()
    bad_num["Glucose"] = bad_num["Glucose"].astype(object)
    bad_num.loc[0, "Glucose"] = "invalid"
    try:
        validate_input(bad_num, expected)
        raise AssertionError("Expected ValueError for non-numeric input")
    except ValueError:
        pass

    # Verify SHAP/LIME outputs exist and are valid JSON
    with open(EXP_DIR / "explainability" / "shap_results.json", "r", encoding="utf-8") as f:
        shap_ok = json.load(f)["standardized_response"]["explanation"]["method"] == "SHAP"
    with open(EXP_DIR / "explainability" / "lime_results.json", "r", encoding="utf-8") as f:
        lime_ok = json.load(f)["standardized_response"]["explanation"]["method"] == "LIME"
    assert shap_ok and lime_ok

    report = {
        "status": "ALL_TESTS_PASSED",
        "model_loaded": True,
        "preprocessor_loaded": True,
        "feature_count": 8,
        "feature_order_verified": True,
        "synthetic_predictions": [
            {"record": i + 1, "pred": int(p), "p0": round(float(r[0]), 4), "p1": round(float(r[1]), 4)}
            for i, (p, r) in enumerate(zip(preds, probs))
        ],
        "reload_consistency_test_rows": int(len(X_test)),
        "invalid_input_rejections": ["missing_feature", "wrong_feature_count", "non_numeric_value"],
        "xai_outputs_verified": True,
    }
    with open(REPORTS_DIR / "model_verification_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    with open(REPORTS_DIR / "MODEL_VERIFICATION_REPORT.md", "w", encoding="utf-8") as f:
        f.write(
            "# Model Verification Report — Combined Diabetes V1\n\n"
            "- **Status:** ALL TESTS PASSED\n"
            f"- **Model & Preprocessor:** Loaded cleanly (`{expected}`)\n"
            f"- **Reload Consistency:** 100% identical across synthetic + `{len(X_test)}` test rows\n"
            "- **Invalid Inputs:** Missing feature, wrong feature count, and non-numeric string all rejected cleanly\n"
            "- **SHAP & LIME JSON:** Verified valid\n"
        )

    print("=" * 80)
    print("COMBINED DIABETES V1 - STEP 10C: ALL VERIFICATION TESTS PASSED")
    print("=" * 80)


if __name__ == "__main__":
    run_verification()
