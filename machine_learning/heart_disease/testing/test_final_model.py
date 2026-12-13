"""
Step 10 (Part B): Verification test suite for `saved_models/heart_model.joblib`.
Verifies all 10 required checks using synthetic (non-patient) records and X_test reload parity.
"""

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

HEART_DIR = Path(__file__).resolve().parents[1]
if str(HEART_DIR) not in sys.path:
    sys.path.insert(0, str(HEART_DIR))

from preprocessing.preprocess import load_and_split_data  # noqa: E402


def validate_input(df: pd.DataFrame, expected_features: list[str]) -> pd.DataFrame:
    missing = [c for c in expected_features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")
    if len(df.columns) != len(expected_features):
        raise ValueError(f"Expected {len(expected_features)} features, got {len(df.columns)}")
    ordered = df[expected_features].copy()
    for col in expected_features:
        ordered[col] = pd.to_numeric(ordered[col], errors="raise")
    return ordered


def run_tests() -> None:
    saved_dir = HEART_DIR / "saved_models"
    final_path = saved_dir / "heart_model.joblib"
    selected_path = saved_dir / "heart_selected_tuned_pipeline.joblib"
    meta_path = saved_dir / "heart_model_metadata.json"

    print("=" * 82)
    print("STEP 10: FINAL HEART DISEASE MODEL VERIFICATION REPORT")
    print("=" * 82)

    model = joblib.load(final_path)
    orig_model = joblib.load(selected_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    expected = meta["expected_input_feature_order"]
    assert len(expected) == 13
    assert list(model.named_steps["preprocessor"].feature_names_in_) == expected
    print(f"[PASS] Loaded {final_path.name} and verified 13 features in exact order")

    synthetic = pd.DataFrame(
        [
            {
                "age": 41, "sex": 0, "cp": 2, "trestbps": 120, "chol": 195,
                "fbs": 0, "restecg": 0, "thalach": 175, "exang": 0, "oldpeak": 0.2,
                "slope": 1, "ca": 0, "thal": 3,
            },
            {
                "age": 62, "sex": 1, "cp": 4, "trestbps": 148, "chol": 270,
                "fbs": 0, "restecg": 2, "thalach": 125, "exang": 1, "oldpeak": 2.4,
                "slope": 2, "ca": np.nan, "thal": np.nan,
            },
        ],
        columns=expected,
    )

    valid_df = validate_input(synthetic, expected)
    preds = model.predict(valid_df)
    probs = model.predict_proba(valid_df)

    assert probs.shape == (2, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    print("[PASS] Synthetic predictions & probability validity verified:")
    for i, (pr, row) in enumerate(zip(preds, probs), start=1):
        print(f"       Synthetic #{i}: Pred={int(pr)} | P(0)={row[0]:.4f}, P(1)={row[1]:.4f}, Sum={row.sum():.4f}")

    _, X_test, _, _ = load_and_split_data()
    assert np.array_equal(model.predict(X_test), orig_model.predict(X_test))
    assert np.allclose(model.predict_proba(X_test), orig_model.predict_proba(X_test), atol=1e-12)
    print(f"[PASS] 100% reload consistency across {len(X_test)} held-out test rows")

    # Missing required feature
    try:
        validate_input(synthetic.drop(columns=["cp"]), expected)
        raise AssertionError("Should reject missing feature")
    except ValueError as e:
        print(f"[PASS] Missing feature rejected: {e}")

    # Invalid non-numeric input
    bad = synthetic.copy()
    bad["age"] = bad["age"].astype(object)
    bad.loc[0, "age"] = "invalid"
    try:
        validate_input(bad, expected)
        raise AssertionError("Should reject invalid string")
    except ValueError as e:
        print(f"[PASS] Non-numeric input rejected: {e}")

    # Incorrect feature count
    try:
        validate_input(synthetic.iloc[:, :8], expected)
        raise AssertionError("Should reject wrong feature count")
    except ValueError as e:
        print(f"[PASS] Incorrect feature count rejected: {e}")

    print("-" * 82)
    print("ALL HEART DISEASE FINAL MODEL TESTS PASSED")
    print("=" * 82)


if __name__ == "__main__":
    run_tests()
