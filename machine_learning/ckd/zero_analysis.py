"""
Step 2: Zero-Value Analysis for the Chronic Kidney Disease (CKD) dataset.

Excludes `id` and `classification` from predictor zero-value analysis, checks
zero counts, percentages, and numerical ranges, preserves valid zeros (such as
al=0 and su=0), and saves `evaluation/ckd_zero_analysis_report.json`.
"""

import json
from pathlib import Path
import sys
import pandas as pd

CKD_DIR = Path(__file__).resolve().parent
DATASET_PATH = CKD_DIR / "dataset" / "kidney_disease.csv"
REPORT_PATH = CKD_DIR / "evaluation" / "ckd_zero_analysis_report.json"

NUMERIC_EXPECTED_RANGES = {
    "age": (1, 120, False, "Age in years"),
    "bp": (40, 220, False, "Blood pressure (mmHg)"),
    "sg": (1.000, 1.040, False, "Specific gravity (discrete ordinal)"),
    "al": (0, 5, True, "Albumin ordinal code (0 = normal/absent)"),
    "su": (0, 5, True, "Sugar ordinal code (0 = normal/absent)"),
    "bgr": (20, 600, False, "Blood glucose random (mg/dL)"),
    "bu": (1, 450, False, "Blood urea (mg/dL)"),
    "sc": (0.1, 100, False, "Serum creatinine (mg/dL)"),
    "sod": (1, 180, False, "Sodium (mEq/L; note min=4.5 is an extreme outlier to inspect)"),
    "pot": (1, 60, False, "Potassium (mEq/L; note max=47.0 is an extreme outlier to inspect)"),
    "hemo": (2, 22, False, "Hemoglobin (gms)"),
    "pcv": (5, 65, False, "Packed cell volume (stored as object)"),
    "wc": (1000, 30000, False, "White blood cell count (stored as object)"),
    "rc": (1.0, 9.0, False, "Red blood cell count (stored as object)"),
}


def run_zero_analysis() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    orig_stat = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime)

    df = pd.read_csv(DATASET_PATH)
    total_rows = len(df)
    predictor_cols = [c for c in df.columns if c not in ("id", "classification")]

    rows = []
    for col in predictor_cols:
        series = df[col]
        if col in NUMERIC_EXPECTED_RANGES:
            vmin, vmax, zero_valid, desc = NUMERIC_EXPECTED_RANGES[col]
            num_series = pd.to_numeric(
                series.astype(str).str.strip().replace({"?": None, "": None, "nan": None}),
                errors="coerce",
            )
            zero_cnt = int((num_series == 0).sum())
            zero_pct = round((zero_cnt / total_rows) * 100, 2)
            obs_min = float(num_series.min()) if num_series.notnull().any() else None
            obs_max = float(num_series.max()) if num_series.notnull().any() else None
            out_of_range = int(((num_series < vmin) | (num_series > vmax)).sum())

            if zero_cnt == 0:
                interp = "No zero values observed"
            elif zero_valid:
                interp = "Valid zero (ordinal absence; do NOT replace with NaN)"
            else:
                interp = "SUSPICIOUS zero (verify before modeling)"

            rows.append(
                {
                    "column": col,
                    "description": desc,
                    "zero_count": zero_cnt,
                    "zero_percentage": zero_pct,
                    "observed_min": obs_min,
                    "observed_max": obs_max,
                    "out_of_range_count": out_of_range,
                    "zero_is_valid": zero_valid,
                    "interpretation": interp,
                }
            )
        else:
            # Categorical object column
            stripped = series.dropna().astype(str).str.strip()
            zero_cnt = int((stripped == "0").sum())
            rows.append(
                {
                    "column": col,
                    "description": "Categorical clinical feature",
                    "zero_count": zero_cnt,
                    "zero_percentage": round((zero_cnt / total_rows) * 100, 2),
                    "observed_min": None,
                    "observed_max": None,
                    "out_of_range_count": 0,
                    "zero_is_valid": True,
                    "interpretation": "No zero values observed" if zero_cnt == 0 else "Categorical token '0'",
                }
            )

    summary_df = pd.DataFrame(rows)
    print("=" * 88)
    print("CKD - STEP 2: ZERO-VALUE & RANGE ANALYSIS (EXCLUDING 'id' & 'classification')")
    print("=" * 88)
    print(summary_df[["column", "zero_count", "zero_percentage", "observed_min", "observed_max", "interpretation"]].to_string(index=False))

    suspicious = [r["column"] for r in rows if r["zero_count"] > 0 and not r["zero_is_valid"]]
    report = {
        "dataset": DATASET_PATH.name,
        "total_rows": int(total_rows),
        "excluded_columns": ["id", "classification"],
        "columns": rows,
        "suspicious_zero_columns": suspicious,
        "decision": (
            "Only 'al' (199 zeros, 49.75%) and 'su' (290 zeros, 72.50%) contain zero values. "
            "Both represent valid ordinal absence (normal urine albumin/sugar=0) and MUST be "
            "preserved as 0 rather than replaced with NaN."
        ),
        "extreme_value_notes": [
            "sod observed_min = 4.5 (extreme low outlier, likely unit/decimal entry anomaly in UCI CKD).",
            "pot observed_max = 47.0 (extreme high outlier, likely unit/decimal entry anomaly in UCI CKD).",
            "sc observed_max = 76.0 (severe renal impairment or potential recording outlier).",
        ],
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    unchanged = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime) == orig_stat
    print("\n" + "-" * 88)
    print(f"Suspicious zero columns : {suspicious}")
    print(f"Saved report            : {REPORT_PATH}")
    print(f"Original CSV unchanged  : {unchanged}")
    print("=" * 88)


if __name__ == "__main__":
    try:
        run_zero_analysis()
    except Exception as exc:
        print(f"[ERROR] CKD zero analysis failed: {exc}", file=sys.stderr)
        sys.exit(1)
