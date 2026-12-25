"""
Step 3: Missing-Value Handling & Biological Zero Report for Diabetes Combined V2 (45,768 records).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import (
    REPORTS_DIR,
    ensure_dirs,
    load_config,
    load_v2_dataset,
    replace_biological_zeros,
    save_json,
)


def run_missing_value_analysis() -> dict:
    ensure_dirs()
    cfg = load_config()
    raw_df = load_v2_dataset()
    feature_order = cfg["feature_order"]
    zero_cols = cfg["zero_as_missing_columns"]
    total = len(raw_df)

    explicit_missing = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns}
    inf_counts = {col: int(np.isinf(raw_df[col]).sum()) for col in raw_df.columns}

    cleaned_X = replace_biological_zeros(raw_df[feature_order], zero_cols)
    missing_after_zero_conv = {
        col: {
            "missing_count": int(cleaned_X[col].isna().sum()),
            "missing_percentage": round(float(cleaned_X[col].isna().sum()) / total * 100.0, 2),
        }
        for col in feature_order
    }

    report = {
        "total_records": total,
        "explicit_nan_before_zero_conversion": explicit_missing,
        "infinite_values": inf_counts,
        "zero_as_missing_columns": zero_cols,
        "missing_after_biological_zero_conversion": missing_after_zero_conv,
        "imputation_strategy": {
            "method": "SimpleImputer(strategy='median')",
            "leakage_control": "Fitted strictly on training data / CV training folds only.",
        },
    }
    save_json(REPORTS_DIR / "missing_value_report.json", report)
    print("Step 3 Missing-Value Analysis complete.")
    return report


if __name__ == "__main__":
    run_missing_value_analysis()
