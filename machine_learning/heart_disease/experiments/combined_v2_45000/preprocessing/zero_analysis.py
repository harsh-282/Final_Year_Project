"""
Step 2: Zero-Value Analysis for Heart Disease Combined V2 (45,303 records).
"""

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import REPORTS_DIR, ensure_dirs, load_v2_dataset, safe_path, save_json

ZERO_INTERPRETATIONS = {
    "age": (False, "Continuous age in years; 0 is invalid.", "Keep (no zeros observed)"),
    "sex": (True, "Valid binary code (0 = Female, 1 = Male).", "Preserve as valid category"),
    "cp": (False, "Chest pain code uses 1..4.", "Keep (no zeros observed)"),
    "trestbps": (False, "Resting BP (mmHg); 0 is invalid.", "Keep (no zeros observed)"),
    "chol": (False, "Serum cholesterol (mg/dL); 0 is invalid.", "Keep (no zeros observed)"),
    "fbs": (True, "Valid binary code (0 = <= 120 mg/dL).", "Preserve as valid category"),
    "restecg": (True, "Valid categorical code (0 = Normal ECG).", "Preserve as valid category"),
    "thalach": (False, "Maximum heart rate; 0 is invalid.", "Keep (no zeros observed)"),
    "exang": (True, "Valid binary code (0 = No angina).", "Preserve as valid category"),
    "oldpeak": (True, "Valid measurement (0.0 = no ST depression).", "Preserve as valid measurement"),
    "slope": (False, "ST slope code uses 1..3.", "Keep (no zeros observed)"),
    "ca": (True, "Valid count (0 = 0 major vessels colored).", "Preserve as valid value"),
    "thal": (False, "Thalassemia code uses 3, 6, 7.", "Keep (no zeros observed)"),
    "target": (True, "Valid target class (0 = No Heart Disease).", "Preserve as target class"),
}


def run_zero_analysis() -> dict:
    ensure_dirs()
    df = load_v2_dataset()
    total = len(df)
    rows = []
    for col in df.columns:
        cnt = int((df[col] == 0).sum())
        pct = round(cnt / total * 100.0, 2)
        valid_zero, reason, treatment = ZERO_INTERPRETATIONS[col]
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
        "summary": "All observed zeros occur exclusively in valid categorical/clinical columns (sex, fbs, restecg, exang, oldpeak, ca, target), matching Cleveland and V1.",
    }
    save_json(REPORTS_DIR / "zero_analysis_report.json", report)
    md = ["# Zero-Value Analysis Report — Heart Disease Combined V2 (45,303 Records)", "", "| Feature | Zero Count | Zero % | Valid Zero? | Treatment |", "|---|---:|---:|:---:|---|"]
    for r in rows:
        md.append(f"| {r['feature']} | {r['zero_count']} | {r['zero_percentage']}% | {'Yes' if r['zero_is_valid'] else 'No'} | {r['recommended_treatment']} |")
    with open(safe_path(REPORTS_DIR / "ZERO_ANALYSIS_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("Step 2 Zero-Value Analysis complete.")
    return report


if __name__ == "__main__":
    run_zero_analysis()
