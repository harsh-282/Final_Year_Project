"""
Step 10 (Part B): Verification test suite for `diabetes_final_model.joblib`.

Tests:
1. Loading the saved final model and metadata JSON.
2. Confirming all 8 expected input features and exact feature order.
3. Generating predictions and class probabilities on synthetic test records.
4. Validating that probabilities are in [0, 1] and sum to ~1.0.
5. Confirming predictions & probabilities match the original saved Random Forest
   pipeline before/after reloading (both on synthetic inputs and held-out X_test).
6. Verifying safe handling of missing (NaN) values and invalid input schemas.
"""

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

DIABETES_DIR = Path(__file__).resolve().parents[1]
if str(DIABETES_DIR) not in sys.path:
    sys.path.insert(0, str(DIABETES_DIR))

from preprocessing.preprocess import load_and_split_data  # noqa: E402


def build_synthetic_test_records(feature_names: list[str]) -> pd.DataFrame:
    """
    Create synthetic (non-patient) test records to verify inference behavior,
    including one record with NaN values to verify median imputation.
    """
    records = [
        {
            "Pregnancies": 1,
            "Glucose": 92.0,
            "BloodPressure": 68.0,
            "SkinThickness": 22.0,
            "Insulin": 85.0,
            "BMI": 23.5,
            "DiabetesPedigreeFunction": 0.25,
            "Age": 24,
        },
        {
            "Pregnancies": 3,
            "Glucose": 134.0,
            "BloodPressure": 76.0,
            "SkinThickness": np.nan,  # Synthetic missing measurement
            "Insulin": np.nan,        # Synthetic missing measurement
            "BMI": 31.2,
            "DiabetesPedigreeFunction": 0.48,
            "Age": 36,
        },
        {
            "Pregnancies": 6,
            "Glucose": 178.0,
            "BloodPressure": 84.0,
            "SkinThickness": 35.0,
            "Insulin": 210.0,
            "BMI": 38.4,
            "DiabetesPedigreeFunction": 0.85,
            "Age": 49,
        },
    ]
    return pd.DataFrame(records, columns=feature_names)


def validate_input_dataframe(df: pd.DataFrame, expected_features: list[str]) -> pd.DataFrame:
    """
    Validate feature presence, exact column order, and numeric convertibility
    before passing inputs to the saved pipeline.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing_cols = [col for col in expected_features if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required input feature(s): {missing_cols}")

    if list(df.columns) != expected_features:
        # Enforce exact expected order if all columns are present
        df = df[expected_features]

    # Ensure all columns are numeric (allows NaN for imputer, rejects text)
    validated = df.copy()
    for col in expected_features:
        validated[col] = pd.to_numeric(validated[col], errors="raise")

    return validated


def run_final_model_tests() -> None:
    """Execute all Step 10 model verification checks and print a test report."""
    saved_models_dir = DIABETES_DIR / "saved_models"
    dataset_path = DIABETES_DIR / "dataset" / "pima-indians-diabetes.csv"
    source_rf_path = saved_models_dir / "random_forest_pipeline.joblib"
    final_model_path = saved_models_dir / "diabetes_final_model.joblib"
    metadata_path = saved_models_dir / "diabetes_model_metadata.json"

    print("=" * 82)
    print("STEP 10: FINAL DIABETES MODEL VERIFICATION REPORT")
    print("=" * 82)

    # Test 1: Load final model & metadata
    assert final_model_path.exists(), f"Missing {final_model_path}"
    assert metadata_path.exists(), f"Missing {metadata_path}"

    final_model = joblib.load(final_model_path)
    source_rf_model = joblib.load(source_rf_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    expected_features = metadata["input_feature_names"]
    assert len(expected_features) == 8, "Expected exactly 8 input features."
    print(f"[PASS] Loaded {final_model_path.name} and {metadata_path.name}")
    print(f"[PASS] Verified 8 expected features in exact order: {expected_features}")

    # Test 2: Confirm pipeline's fitted ColumnTransformer feature order matches metadata
    preprocessor = final_model.named_steps["preprocessor"]
    pipeline_features = list(preprocessor.feature_names_in_)
    assert pipeline_features == expected_features, (
        f"Feature order mismatch: {pipeline_features} vs {expected_features}"
    )
    print("[PASS] Pipeline feature_names_in_ matches metadata feature order")

    # Test 3: Synthetic test records (predictions + probability validity)
    synthetic_df = build_synthetic_test_records(expected_features)
    validated_synthetic = validate_input_dataframe(synthetic_df, expected_features)

    preds = final_model.predict(validated_synthetic)
    probs = final_model.predict_proba(validated_synthetic)

    assert probs.shape == (len(validated_synthetic), 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    prob_sums = probs.sum(axis=1)
    assert np.allclose(prob_sums, 1.0, atol=1e-6)
    print("[PASS] Synthetic predictions & valid probability sums (~1.0) verified:")
    for idx, (pred, prob_row) in enumerate(zip(preds, probs), start=1):
        label = metadata["class_labels"][str(int(pred))]
        print(
            f"       Synthetic Record #{idx}: Pred={int(pred)} ({label}) | "
            f"P(0)={prob_row[0]:.4f}, P(1)={prob_row[1]:.4f}, Sum={prob_row.sum():.4f}"
        )

    # Test 4: Consistency before and after saving/reloading
    orig_preds = source_rf_model.predict(validated_synthetic)
    orig_probs = source_rf_model.predict_proba(validated_synthetic)
    assert np.array_equal(preds, orig_preds), "Synthetic predictions differ after reload!"
    assert np.allclose(probs, orig_probs, atol=1e-12), "Synthetic probabilities differ!"

    _, X_test, _, _ = load_and_split_data(dataset_path)
    assert np.array_equal(final_model.predict(X_test), source_rf_model.predict(X_test))
    assert np.allclose(
        final_model.predict_proba(X_test), source_rf_model.predict_proba(X_test), atol=1e-12
    )
    print(
        f"[PASS] Predictions & probabilities 100% consistent before/after reload "
        f"(synthetic + {len(X_test)} held-out test rows)"
    )

    # Test 5: Invalid / missing input error handling
    # 5a. Missing required column
    try:
        validate_input_dataframe(synthetic_df.drop(columns=["Glucose"]), expected_features)
        raise AssertionError("Expected ValueError for missing column")
    except ValueError as exc:
        print(f"[PASS] Missing column rejected cleanly: {exc}")

    # 5b. Non-numeric string value
    bad_type_df = synthetic_df.copy()
    bad_type_df["Glucose"] = bad_type_df["Glucose"].astype(object)
    bad_type_df.loc[0, "Glucose"] = "not_a_number"
    try:
        validate_input_dataframe(bad_type_df, expected_features)
        raise AssertionError("Expected ValueError for non-numeric input")
    except ValueError as exc:
        print(f"[PASS] Non-numeric input rejected cleanly: {exc}")

    # 5c. Wrong number of columns directly into pipeline
    try:
        final_model.predict(synthetic_df.iloc[:, :5])
        raise AssertionError("Expected ValueError for wrong feature count")
    except ValueError as exc:
        print(f"[PASS] Wrong feature count rejected cleanly: {type(exc).__name__}")

    print("-" * 82)
    print("ALL STEP 10 FINAL MODEL TESTS PASSED")
    print("=" * 82)


if __name__ == "__main__":
    try:
        run_final_model_tests()
    except Exception as error:
        print(f"[FAIL] Final model test failed: {error}", file=sys.stderr)
        sys.exit(1)
