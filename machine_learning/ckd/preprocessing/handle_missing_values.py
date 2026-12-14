"""
Step 3: String Cleaning, Safe Numeric Conversion, Target Cleaning &
Missing-Value Analysis for the Chronic Kidney Disease (CKD) dataset.

Never modifies the original CSV. Provides reusable `clean_ckd_dataframe()`
and `clean_raw_input_features()` helpers for preprocessing and inference.
"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

CKD_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = CKD_DIR / "dataset" / "kidney_disease.csv"
REPORT_PATH = CKD_DIR / "evaluation" / "ckd_cleaning_report.json"

TARGET_COLUMN = "classification"
ID_COLUMN = "id"

STRING_CLEAN_COLUMNS = [
    "rbc", "pc", "pcc", "ba", "pcv", "wc", "rc",
    "htn", "dm", "cad", "appet", "pe", "ane", "classification",
]
NUMERIC_FROM_STRING_COLUMNS = ["pcv", "wc", "rc"]
CONTINUOUS_NUMERIC_FEATURES = ["age", "bp", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc"]
ORDINAL_NUMERIC_FEATURES = ["sg", "al", "su"]
CATEGORICAL_FEATURES = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
MISSING_TOKENS = {"?", "", "nan", "none", "null", "na", "n/a"}


def clean_string_token(value):
    """Strip whitespace/tabs and lowercase; convert missing tokens to np.nan."""
    if pd.isna(value):
        return np.nan
    text = str(value).replace("\t", "").strip().lower()
    if text in MISSING_TOKENS:
        return np.nan
    return text


def clean_raw_input_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean string anomalies and safely cast pcv, wc, rc to numeric on feature columns."""
    cleaned = df.copy()
    for col in STRING_CLEAN_COLUMNS:
        if col in cleaned.columns and col != TARGET_COLUMN:
            cleaned[col] = cleaned[col].apply(clean_string_token)
    for col in NUMERIC_FROM_STRING_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
    return cleaned


def clean_ckd_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Apply full string cleaning, numeric conversion, and target validation.
    Returns (cleaned_df, cleaning_summary).
    """
    cleaned = df.copy()
    before_unique_target = {str(k): int(v) for k, v in cleaned[TARGET_COLUMN].value_counts(dropna=False).items()}

    # Clean all string/object columns including classification
    for col in STRING_CLEAN_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].apply(clean_string_token)

    # Convert pcv, wc, rc safely to numeric (invalid tokens become NaN)
    for col in NUMERIC_FROM_STRING_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Verify target labels (never impute missing/invalid targets)
    valid_targets = {"ckd", "notckd"}
    invalid_mask = ~cleaned[TARGET_COLUMN].isin(valid_targets)
    dropped_invalid_targets = int(invalid_mask.sum())
    if dropped_invalid_targets > 0:
        cleaned = cleaned.loc[~invalid_mask].reset_index(drop=True)

    after_unique_target = {str(k): int(v) for k, v in cleaned[TARGET_COLUMN].value_counts(dropna=False).items()}
    assert set(after_unique_target.keys()) == valid_targets, f"Unexpected targets: {after_unique_target}"

    summary = {
        "rows_before_target_filter": int(len(df)),
        "rows_dropped_invalid_target": dropped_invalid_targets,
        "rows_after_cleaning": int(len(cleaned)),
        "target_counts_before": before_unique_target,
        "target_counts_after": after_unique_target,
        "numeric_converted_columns": NUMERIC_FROM_STRING_COLUMNS,
        "string_cleaned_columns": STRING_CLEAN_COLUMNS,
    }
    return cleaned, summary


def run_cleaning_report() -> None:
    orig_stat = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime)
    raw_df = pd.read_csv(DATASET_PATH)
    cleaned_df, summary = clean_ckd_dataframe(raw_df)

    feature_cols = [c for c in cleaned_df.columns if c not in (ID_COLUMN, TARGET_COLUMN)]
    missing_rows = []
    for col in feature_cols:
        cnt = int(cleaned_df[col].isnull().sum())
        missing_rows.append(
            {
                "column": col,
                "dtype_after_cleaning": str(cleaned_df[col].dtype),
                "missing_count": cnt,
                "missing_pct": round((cnt / len(cleaned_df)) * 100, 2),
                "imputation_strategy": (
                    "SimpleImputer(strategy='median')"
                    if col in CONTINUOUS_NUMERIC_FEATURES + ORDINAL_NUMERIC_FEATURES
                    else "SimpleImputer(strategy='most_frequent')"
                ),
            }
        )

    miss_df = pd.DataFrame(missing_rows).sort_values(by="missing_count", ascending=False)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "cleaning_summary": summary,
                "missing_values_after_cleaning": missing_rows,
            },
            f,
            indent=2,
        )

    unchanged = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime) == orig_stat
    print("=" * 84)
    print("CKD - STEP 3: STRING CLEANING, NUMERIC CONVERSION & MISSING-VALUE REPORT")
    print("=" * 84)
    print(f"Target before cleaning : {summary['target_counts_before']}")
    print(f"Target after cleaning  : {summary['target_counts_after']} (dropped invalid: {summary['rows_dropped_invalid_target']})")
    print(f"dm unique after clean  : {sorted(cleaned_df['dm'].dropna().unique().tolist())}")
    print(f"cad unique after clean : {sorted(cleaned_df['cad'].dropna().unique().tolist())}")
    print("\nMissing Values After Cleaning (Top columns):")
    print(miss_df[miss_df["missing_count"] > 0].to_string(index=False))
    print(f"\nSaved cleaning report  : {REPORT_PATH}")
    print(f"Original CSV unchanged : {unchanged}")
    print("=" * 84)


if __name__ == "__main__":
    try:
        run_cleaning_report()
    except Exception as exc:
        print(f"[ERROR] CKD cleaning failed: {exc}", file=sys.stderr)
        sys.exit(1)
