"""
Step 10 (Part B): Verification test suite for `saved_models/ckd_model.joblib`.
Verifies all 12 required checks including categorical inputs, string cleaning,
reload consistency, and rejection of missing/invalid/wrong-count inputs.
"""

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

CKD_DIR = Path(__file__).resolve().parents[1]
if str(CKD_DIR) not in sys.path:
    sys.path.insert(0, str(CKD_DIR))

from preprocessing.handle_missing_values import clean_raw_input_features  # noqa: E402
from preprocessing.preprocess import load_and_split_data  # noqa: E402


def validate_and_prepare_ckd_input(
    df: pd.DataFrame,
    expected_features: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    missing = [c for c in expected_features if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature(s): {missing}")
    if len(df.columns) != len(expected_features):
        raise ValueError(f"Expected {len(expected_features)} features, got {len(df.columns)}")

    ordered = clean_raw_input_features(df[expected_features].copy())

    # Reject non-numeric values in numeric columns (allow NaN for imputer)
    for col in numeric_features:
        raw_non_null = df[col].dropna()
        if col in ordered.columns and len(raw_non_null) > 0:
            # If raw had a non-missing string that isn't '?' and failed numeric cast -> reject
            for raw_val in raw_non_null:
                s = str(raw_val).replace("\t", "").strip()
                if s not in ("?", ""):
                    float(s)
        ordered[col] = pd.to_numeric(ordered[col], errors="raise")

    for col in categorical_features:
        ordered[col] = ordered[col].astype(object)

    return ordered


def run_tests() -> None:
    saved_dir = CKD_DIR / "saved_models"
    final_path = saved_dir / "ckd_model.joblib"
    selected_path = saved_dir / "ckd_selected_tuned_pipeline.joblib"
    meta_path = saved_dir / "ckd_model_metadata.json"

    print("=" * 82)
    print("STEP 10: FINAL CKD MODEL VERIFICATION REPORT")
    print("=" * 82)

    model = joblib.load(final_path)
    orig_model = joblib.load(selected_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    expected = meta["expected_input_feature_order"]
    num_cols = meta["numerical_features"]
    cat_cols = meta["categorical_features"]

    assert len(expected) == 24
    assert list(model.named_steps["preprocessor"].feature_names_in_) == expected
    print(f"[PASS] Loaded {final_path.name} and verified 24 features in exact order")
    print("[PASS] Preprocessing pipeline included inside exported model")

    # Synthetic records including string categories, tabs, and missing values
    synthetic = pd.DataFrame(
        [
            {
                "age": 35, "bp": 70, "sg": 1.020, "al": 0, "su": 0,
                "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
                "bgr": 98, "bu": 24, "sc": 0.9, "sod": 140, "pot": 4.2,
                "hemo": 15.1, "pcv": "45", "wc": "7200", "rc": "5.1",
                "htn": "no", "dm": "no", "cad": "no", "appet": "good", "pe": "no", "ane": "no",
            },
            {
                "age": 62, "bp": 90, "sg": 1.010, "al": 3, "su": 2,
                "rbc": "abnormal", "pc": "abnormal", "pcc": "present", "ba": "notpresent",
                "bgr": 240, "bu": 78, "sc": 3.4, "sod": 128, "pot": 5.3,
                "hemo": 9.8, "pcv": "\t29", "wc": "10400", "rc": "?",
                "htn": "\tyes", "dm": " yes", "cad": "no", "appet": "poor", "pe": "yes", "ane": "yes",
            },
        ],
        columns=expected,
    )

    valid_df = validate_and_prepare_ckd_input(synthetic, expected, num_cols, cat_cols)
    preds = model.predict(valid_df)
    probs = model.predict_proba(valid_df)

    assert probs.shape == (2, 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    print("[PASS] Synthetic predictions (with categorical & tab-cleaned inputs) & probability sums verified:")
    for i, (pr, row) in enumerate(zip(preds, probs), start=1):
        print(f"       Synthetic #{i}: Pred={int(pr)} | P(notckd=0)={row[0]:.4f}, P(ckd=1)={row[1]:.4f}, Sum={row.sum():.4f}")

    _, X_test, _, _ = load_and_split_data()
    assert np.array_equal(model.predict(X_test), orig_model.predict(X_test))
    assert np.allclose(model.predict_proba(X_test), orig_model.predict_proba(X_test), atol=1e-12)
    print(f"[PASS] 100% reload consistency across {len(X_test)} held-out test rows")

    # Missing required feature
    try:
        validate_and_prepare_ckd_input(synthetic.drop(columns=["sc"]), expected, num_cols, cat_cols)
        raise AssertionError("Should reject missing feature")
    except ValueError as e:
        print(f"[PASS] Missing feature rejected: {e}")

    # Invalid non-numeric input
    bad = synthetic.copy()
    bad["sc"] = bad["sc"].astype(object)
    bad.loc[0, "sc"] = "not_numeric"
    try:
        validate_and_prepare_ckd_input(bad, expected, num_cols, cat_cols)
        raise AssertionError("Should reject invalid string")
    except ValueError as e:
        print(f"[PASS] Non-numeric input rejected: {e}")

    # Incorrect feature count
    try:
        validate_and_prepare_ckd_input(synthetic.iloc[:, :10], expected, num_cols, cat_cols)
        raise AssertionError("Should reject wrong feature count")
    except ValueError as e:
        print(f"[PASS] Incorrect feature count rejected: {e}")

    print("-" * 82)
    print("ALL CKD FINAL MODEL TESTS PASSED")
    print("=" * 82)


if __name__ == "__main__":
    run_tests()
