"""
Step 3: Missing-Value Handling for Diabetes Combined Dataset (Version 1).

Applies justified zero-to-NaN conversions on Glucose, BloodPressure, SkinThickness,
Insulin, and BMI (preserving Pregnancies=0 and Outcome=0). Saves missing_value_report.json.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parents[1]
DIABETES_DIR = EXP_DIR.parents[1]
COMBINED_CSV = DIABETES_DIR / "dataset" / "diabetes_dataset_10768.csv"
REPORTS_DIR = EXP_DIR / "reports"

FEATURE_ORDER = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COL = "Outcome"
ZERO_AS_MISSING_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def replace_unrecorded_zeros(X_df: pd.DataFrame) -> pd.DataFrame:
    """Convert biologically unrecorded zeros to NaN without modifying Pregnancies."""
    cleaned = X_df.copy()
    for col in ZERO_AS_MISSING_COLS:
        cleaned[col] = cleaned[col].replace(0, np.nan)
    return cleaned


def run_missing_value_report() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(COMBINED_CSV)
    X_raw = df[FEATURE_ORDER].copy()
    X_marked = replace_unrecorded_zeros(X_raw)

    total = len(X_marked)
    report_rows = []
    for col in FEATURE_ORDER:
        explicit_nan = int(X_raw[col].isnull().sum())
        after_conv = int(X_marked[col].isnull().sum())
        report_rows.append(
            {
                "feature": col,
                "explicit_nan_before": explicit_nan,
                "zero_converted_to_nan": after_conv - explicit_nan,
                "total_missing_after_conversion": after_conv,
                "missing_pct": round((after_conv / total) * 100, 2),
            }
        )

    out_df = pd.DataFrame(report_rows)
    print("=" * 84)
    print("COMBINED DIABETES V1 - STEP 3: MISSING-VALUE REPORT (POST ZERO-TO-NAN)")
    print("=" * 84)
    print(out_df.to_string(index=False))

    with open(REPORTS_DIR / "missing_value_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": COMBINED_CSV.name,
                "total_rows": total,
                "zero_as_missing_columns": ZERO_AS_MISSING_COLS,
                "imputation_note": "Imputers are fitted strictly on X_train (never on full dataset).",
                "columns": report_rows,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    run_missing_value_report()
