"""
Step 2: Zero-Value Analysis for CKD Combined V2 (45,400 records).
Preserves valid ordinal zeros (al=0, su=0).
"""

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import REPORTS_DIR, clean_string_columns, ensure_dirs, load_config, load_v2_dataset, safe_path, save_json

ZERO_RULES = {
    "al": (True, "Valid ordinal level (0 = absence of albumin in urine).", "Preserve as valid ordinal value"),
    "su": (True, "Valid ordinal level (0 = absence of sugar in urine).", "Preserve as valid ordinal value"),
}


def run_zero_analysis() -> dict:
    ensure_dirs()
    cfg = load_config()
    df = clean_string_columns(load_v2_dataset(), cfg)
    total = len(df)

    rows = []
    for col in cfg["numerical_features"]:
        cnt = int((df[col] == 0).sum())
        pct = round(cnt / total * 100.0, 2)
        if col in ZERO_RULES:
            valid_zero, reason, treatment = ZERO_RULES[col]
        else:
            valid_zero = cnt == 0
            reason = "No zeros observed." if cnt == 0 else "Physiological measurement where 0 is suspicious."
            treatment = "Keep (no zeros observed)" if cnt == 0 else "Investigate / treat as NaN"
        rows.append({
            "feature": col,
            "zero_count": cnt,
            "zero_percentage": pct,
            "zero_is_valid": valid_zero,
            "suspicious_missing": (not valid_zero) and (cnt > 0),
            "recommended_treatment": treatment,
            "reason": reason,
        })

    report = {
        "total_records": total,
        "features": rows,
        "summary": "Zeros appear only in valid ordinal urine measurements al (0) and su (0), matching original UCI CKD and V1.",
    }
    save_json(REPORTS_DIR / "zero_analysis_report.json", report)
    md = ["# Zero-Value Analysis Report — CKD Combined V2 (45,400 Records)", "", "| Feature | Zero Count | Zero % | Valid Zero? | Treatment |", "|---|---:|---:|:---:|---|"]
    for r in rows:
        md.append(f"| {r['feature']} | {r['zero_count']} | {r['zero_percentage']}% | {'Yes' if r['zero_is_valid'] else 'No'} | {r['recommended_treatment']} |")
    with open(safe_path(REPORTS_DIR / "ZERO_ANALYSIS_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("Step 2 Zero-Value Analysis complete.")
    return report


if __name__ == "__main__":
    run_zero_analysis()
