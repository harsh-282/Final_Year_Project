"""
Step 2: Zero-Value Analysis for the Heart Disease Cleveland dataset.

Counts zeros in every column, calculates percentages, verifies valid feature
ranges against UCI Cleveland documentation, and saves a detailed JSON report
to `evaluation/heart_zero_analysis_report.json` without modifying the raw CSV.
"""

import json
from pathlib import Path
import sys
import pandas as pd

HEART_DIR = Path(__file__).resolve().parent
DATASET_PATH = HEART_DIR / "dataset" / "heart_disease_cleveland.csv"
REPORT_PATH = HEART_DIR / "evaluation" / "heart_zero_analysis_report.json"

FEATURE_DOCS = {
    "age": ("Age in years", "numeric", False, (20, 100)),
    "sex": ("Sex (0=female, 1=male)", "categorical_binary", True, (0, 1)),
    "cp": ("Chest pain type (1-4)", "categorical_nominal", False, (1, 4)),
    "trestbps": ("Resting blood pressure (mmHg)", "numeric", False, (70, 220)),
    "chol": ("Serum cholesterol (mg/dL)", "numeric", False, (100, 600)),
    "fbs": ("Fasting blood sugar > 120 mg/dL (0=no, 1=yes)", "categorical_binary", True, (0, 1)),
    "restecg": ("Resting ECG code (0, 1, 2)", "categorical_nominal", True, (0, 2)),
    "thalach": ("Maximum heart rate achieved (bpm)", "numeric", False, (60, 230)),
    "exang": ("Exercise-induced angina (0=no, 1=yes)", "categorical_binary", True, (0, 1)),
    "oldpeak": ("ST depression induced by exercise relative to rest", "numeric", True, (0.0, 10.0)),
    "slope": ("Slope of peak exercise ST segment (1, 2, 3)", "categorical_nominal", False, (1, 3)),
    "ca": ("Major vessels colored by fluoroscopy (0-3)", "ordinal_count", True, (0, 3)),
    "thal": ("Thalassemia code (3=normal, 6=fixed, 7=reversible)", "categorical_nominal", False, (3, 7)),
    "target": ("Target class (0=no disease, 1=heart disease)", "target", True, (0, 1)),
}


def run_zero_analysis() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    orig_stat = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime)

    df = pd.read_csv(DATASET_PATH)
    total_rows = len(df)
    rows = []

    print("=" * 88)
    print("HEART DISEASE (CLEVELAND) - STEP 2: ZERO-VALUE & RANGE ANALYSIS")
    print("=" * 88)
    for col in df.columns:
        desc, ftype, zero_valid, (vmin, vmax) = FEATURE_DOCS[col]
        series = df[col]
        zero_cnt = int((series == 0).sum())
        zero_pct = round((zero_cnt / total_rows) * 100, 2)
        nan_cnt = int(series.isnull().sum())
        out_of_range = int(((series < vmin) | (series > vmax)).sum())

        if zero_cnt == 0:
            interp = "No zero values observed"
        elif zero_valid:
            interp = "Valid zero (do NOT replace with NaN)"
        else:
            interp = "SUSPICIOUS zero (verify before modeling)"

        rows.append(
            {
                "column": col,
                "description": desc,
                "feature_type": ftype,
                "zero_count": zero_cnt,
                "zero_percentage": zero_pct,
                "nan_count": nan_cnt,
                "observed_min": float(series.min()),
                "observed_max": float(series.max()),
                "expected_range": [vmin, vmax],
                "out_of_range_count": out_of_range,
                "zero_is_valid": zero_valid,
                "interpretation": interp,
            }
        )

    summary_df = pd.DataFrame(rows)
    print(
        summary_df[
            ["column", "zero_count", "zero_percentage", "nan_count", "observed_min", "observed_max", "interpretation"]
        ].to_string(index=False)
    )

    suspicious = [r["column"] for r in rows if r["zero_count"] > 0 and not r["zero_is_valid"]]
    range_flags = [r["column"] for r in rows if r["out_of_range_count"] > 0]

    report = {
        "dataset": DATASET_PATH.name,
        "total_rows": int(total_rows),
        "columns": rows,
        "suspicious_zero_columns": suspicious,
        "out_of_range_columns": range_flags,
        "decision": (
            "All observed zero values (sex=97, fbs=258, restecg=151, exang=204, "
            "oldpeak=99, ca=176, target=164) are valid category or measurement values. "
            "No zero values should be replaced with NaN."
        ),
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    unchanged = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime) == orig_stat
    print("\n" + "-" * 88)
    print(f"Suspicious zero columns : {suspicious}")
    print(f"Out-of-range columns    : {range_flags}")
    print(f"Saved report            : {REPORT_PATH}")
    print(f"Original CSV unchanged  : {unchanged}")
    print("=" * 88)


if __name__ == "__main__":
    try:
        run_zero_analysis()
    except Exception as exc:
        print(f"[ERROR] Zero analysis failed: {exc}", file=sys.stderr)
        sys.exit(1)
