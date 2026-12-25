"""
Step 3: String Cleaning & Missing-Value Analysis for CKD Combined V1 (10,400 records).
"""

import sys
from pathlib import Path
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import (
    REPORTS_DIR,
    clean_string_columns,
    ensure_dirs,
    load_combined_dataset,
    load_config,
    save_json,
)


def run_missing_value_analysis() -> dict:
    ensure_dirs()
    cfg = load_config()
    df = clean_string_columns(load_combined_dataset(), cfg)
    total = len(df)

    missing_summary = {}
    for col in cfg["feature_order"]:
        cnt = int(df[col].isna().sum())
        missing_summary[col] = {
            "missing_count": cnt,
            "missing_percentage": round(cnt / total * 100.0, 2),
        }

    invalid_cats = {}
    for col, allowed in cfg["allowed_categorical_values"].items():
        allowed_set = set(allowed)
        non_null = df[col].dropna().unique()
        invalid_cats[col] = sorted([str(v) for v in non_null if str(v) not in allowed_set])

    target_vc = {str(k): int(v) for k, v in df[cfg["target_column"]].value_counts(dropna=False).items()}

    report = {
        "total_records": total,
        "target_classes_after_cleaning": target_vc,
        "missing_by_feature": missing_summary,
        "invalid_categorical_tokens": invalid_cats,
        "imputation_strategy": {
            "numerical_features": "SimpleImputer(strategy='median')",
            "categorical_features": "SimpleImputer(strategy='most_frequent')",
            "leakage_control": "Imputers fitted strictly on training data / CV training folds only.",
        },
    }
    save_json(REPORTS_DIR / "missing_value_report.json", report)
    print(f"Step 3 Missing-Value Analysis complete. Target={target_vc}")
    return report


if __name__ == "__main__":
    run_missing_value_analysis()
