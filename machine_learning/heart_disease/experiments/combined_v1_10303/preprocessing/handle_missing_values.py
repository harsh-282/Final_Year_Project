"""
Step 3: Missing-Value Handling & Categorical Code Verification
for Heart Disease Combined V1 (10,303 records).
"""

import sys
from pathlib import Path
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import REPORTS_DIR, ensure_dirs, load_combined_dataset, load_config, save_json


def run_missing_value_analysis() -> dict:
    ensure_dirs()
    cfg = load_config()
    df = load_combined_dataset()
    total = len(df)

    missing_summary = {}
    for col in df.columns:
        cnt = int(df[col].isna().sum())
        if cnt > 0:
            missing_summary[col] = {
                "missing_count": cnt,
                "missing_percentage": round(cnt / total * 100.0, 4),
            }

    # Check discrete/categorical values against allowed schema
    invalid_codes = {}
    for col, allowed in cfg["allowed_discrete_values"].items():
        allowed_set = set(allowed)
        non_null = df[col].dropna()
        unexpected = sorted({float(v) for v in non_null if float(v) not in allowed_set})
        invalid_codes[col] = unexpected

    report = {
        "total_records": total,
        "features_with_missing_values": missing_summary,
        "total_missing_cells": int(df.isna().sum().sum()),
        "invalid_categorical_codes": invalid_codes,
        "imputation_strategy": {
            "numerical_features": "SimpleImputer(strategy='median')",
            "ordinal_binary_features": "SimpleImputer(strategy='most_frequent')",
            "nominal_features": "SimpleImputer(strategy='most_frequent')",
            "leakage_control": "Imputers are fitted strictly on training data / CV training folds only.",
        },
    }
    save_json(REPORTS_DIR / "missing_value_report.json", report)
    print(f"Step 3 Missing-Value Analysis complete. Missing columns: {list(missing_summary.keys())}")
    return report


if __name__ == "__main__":
    run_missing_value_analysis()

