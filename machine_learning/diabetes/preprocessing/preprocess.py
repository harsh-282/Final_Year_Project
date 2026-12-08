"""
Reusable preprocessing pipeline for the PIMA Indians Diabetes dataset.

This script:
1. Loads the raw CSV in read-only mode (never modifying the original file).
2. Replaces biologically unrecorded zero values in selected columns with NaN.
3. Splits the data into stratified 80% train / 20% test sets before fitting
   any transformers to prevent data leakage.
4. Fits a Scikit-learn Pipeline (median imputation + standard scaling) on the
   training set only, transforms train/test sets, and saves the fitted pipeline
   with Joblib into `machine_learning/diabetes/saved_models/`.
"""

from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Standard 9 column names for the headerless PIMA Indians Diabetes CSV dataset
PIMA_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]

TARGET_COLUMN = "Outcome"

# Columns where 0 represents an unrecorded measurement rather than a valid value.
# Note: Pregnancies and Outcome zeros are valid and are NOT replaced with NaN.
ZERO_AS_MISSING_COLUMNS = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
]


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load the PIMA Diabetes CSV dataset in read-only mode."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at: {csv_path}\n"
            "Please place 'pima-indians-diabetes.csv' inside "
            "'machine_learning/diabetes/dataset/'."
        )

    # Check whether the CSV already contains a header row
    first_row = pd.read_csv(csv_path, nrows=1, header=None)
    has_header = TARGET_COLUMN in first_row.iloc[0].astype(str).values

    if has_header:
        return pd.read_csv(csv_path)
    return pd.read_csv(csv_path, header=None, names=PIMA_COLUMNS)


def replace_unrecorded_zeros(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace 0 with NaN only in physiological columns where 0 indicates a missing
    measurement. Leaves Pregnancies untouched.
    """
    cleaned_df = features_df.copy()
    for col in ZERO_AS_MISSING_COLUMNS:
        cleaned_df[col] = cleaned_df[col].replace(0, np.nan)
    return cleaned_df


def build_preprocessing_pipeline(feature_names: list[str]) -> ColumnTransformer:
    """
    Create a reusable Scikit-learn preprocessing pipeline:
    - SimpleImputer(strategy="median") to fill missing values
    - StandardScaler() to standardize numerical features
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, feature_names),
        ],
        remainder="drop",
    )
    return preprocessor


def load_and_split_data(csv_path: Path):
    """
    Load dataset, separate X and y, mark unrecorded zeros as NaN, and perform
    an 80/20 stratified train-test split.
    """
    df = load_dataset(csv_path)

    # Separate input features (X) and target variable (y)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Treat 0 as missing in Glucose, BloodPressure, SkinThickness, Insulin, BMI
    X = replace_unrecorded_zeros(X)

    # Split before fitting any imputer/scaler to avoid data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def run_preprocessing(csv_path: Path, model_output_path: Path) -> None:
    """Execute the full preprocessing workflow, print diagnostics, and save pipeline."""
    print("=" * 75)
    print("PIMA INDIANS DIABETES - REUSABLE PREPROCESSING PIPELINE")
    print("=" * 75)

    # Record original CSV file metadata to confirm it remains untouched
    original_size = csv_path.stat().st_size
    original_mtime = csv_path.stat().st_mtime

    # 1-5. Load, separate X/y, mark unrecorded zeros as NaN, and split 80/20
    X_train, X_test, y_train, y_test = load_and_split_data(csv_path)
    feature_names = list(X_train.columns)

    # 6. Build the Scikit-learn preprocessing pipeline
    preprocessor = build_preprocessing_pipeline(feature_names)

    # 7. Fit ONLY on training data to prevent data leakage
    preprocessor.fit(X_train)

    # 8. Transform both training and testing sets using the fitted pipeline
    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # 9. Display required diagnostics
    print("\n--- 1. Feature Names ---")
    for idx, name in enumerate(feature_names, start=1):
        print(f"  {idx}. {name}")

    print("\n--- 2. Dataset Shapes ---")
    print(f"  X_train (raw)       : {X_train.shape}")
    print(f"  X_test (raw)        : {X_test.shape}")
    print(f"  X_train (processed) : {X_train_processed.shape}")
    print(f"  X_test (processed)  : {X_test_processed.shape}")
    print(f"  y_train             : {y_train.shape}")
    print(f"  y_test              : {y_test.shape}")

    print("\n--- 3. Missing Values BEFORE Imputation ---")
    before_df = pd.DataFrame(
        {
            "Train_Missing": X_train.isnull().sum(),
            "Test_Missing": X_test.isnull().sum(),
        }
    )
    print(before_df)
    print(f"  Total missing in X_train before imputation: {int(X_train.isnull().sum().sum())}")
    print(f"  Total missing in X_test before imputation : {int(X_test.isnull().sum().sum())}")

    print("\n--- 4. Missing Values AFTER Imputation ---")
    train_missing_after = int(np.isnan(X_train_processed).sum())
    test_missing_after = int(np.isnan(X_test_processed).sum())
    print(f"  Total missing in X_train after imputation : {train_missing_after}")
    print(f"  Total missing in X_test after imputation  : {test_missing_after}")

    # 10. Save the fitted preprocessing pipeline using Joblib
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, model_output_path)
    print("\n--- 5. Saved Preprocessing Pipeline ---")
    print(f"  Saved to: {model_output_path}")

    # Confirm original CSV was not modified
    unchanged = (
        csv_path.stat().st_size == original_size
        and csv_path.stat().st_mtime == original_mtime
    )
    print("\n--- 6. Original CSV Integrity Check ---")
    print(f"  Original CSV unchanged: {unchanged} ({csv_path.name})")
    print("=" * 75)


if __name__ == "__main__":
    diabetes_dir = Path(__file__).resolve().parents[1]
    dataset_file = diabetes_dir / "dataset" / "pima-indians-diabetes.csv"
    saved_pipeline_file = diabetes_dir / "saved_models" / "diabetes_preprocessor.joblib"

    try:
        run_preprocessing(dataset_file, saved_pipeline_file)
    except FileNotFoundError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print(f"[ERROR] Preprocessing failed: {error}", file=sys.stderr)
        sys.exit(1)
