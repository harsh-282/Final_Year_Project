"""
Step 3: Missing-Value Handling & Categorical Code Verification
for Heart Disease Combined V2 (45,303 records).
"""

import sys
from pathlib import Path
import numpy as np

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import REPORTS_DIR, ensure_dirs, load_config, load_v2_dataset, save_json


def run_missing_value_analysis() -> dict:
    ensure_dirs()
    cfg = load_config()
    df = load_v2_dataset()
    total = len(df)

    missing_summary = {}
    for col in df.columns:
        cnt = int(df[col].isna().sum())
        if cnt > 0:
            missing_summary[col] = {"missing_count": cnt, "missing_percentage": round(cnt / total * 100.0, 4)}

    inf_counts = {col: int(np.isinf(df[col]).sum()) for col in df.columns}
    invalid_codes = {}
    for col, allowed in cfg["allowed_discrete_values"].items():
        allowed_set = set(allowed)
        non_null = df[col].dropna()
        invalid_codes[col] = sorted({float(v) for v in non_null if float(v) not in allowed_set})

    report = {
        "total_records": total,
        "features_with_missing_values": missing_summary,
        "infinite_values": inf_counts,
        "invalid_categorical_codes": invalid_codes,
        "imputation_strategy": {
            "numerical_features": "SimpleImputer(strategy='median')",
            "ordinal_binary_features": "SimpleImputer(strategy='most_frequent')",
            "nominal_features": "SimpleImputer(strategy='most_frequent')",
            "leakage_control": "Fitted strictly on training data / CV training folds only.",
        },
    }
    save_json(REPORTS_DIR / "missing_value_report.json", report)
    print(f"Step 3 Missing-Value Analysis complete. Missing columns: {list(missing_summary.keys())}")
    return report


if __name__ == "__main__":
    run_missing_value_analysis()
