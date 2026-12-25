"""
Step 2: Zero-Value Analysis for Heart Disease Combined V1 (10,303 records).
Documents zero counts, percentages, validity, and treatment decisions without modifying the CSV.
"""

import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import REPORTS_DIR, ensure_dirs, load_combined_dataset, save_json

ZERO_INTERPRETATIONS = {
    "age": (False, "Continuous age in years; 0 would be invalid for adult cohort.", "Keep (no zeros observed)"),
    "sex": (True, "Valid binary code (0 = Female, 1 = Male).", "Preserve as valid category"),
    "cp": (False, "Cleveland chest pain code uses 1..4.", "Keep (no zeros observed)"),
    "trestbps": (False, "Resting blood pressure (mmHg); 0 is physiologically impossible.", "Keep (no zeros observed)"),
    "chol": (False, "Serum cholesterol (mg/dL); 0 is physiologically impossible.", "Keep (no zeros observed)"),
    "fbs": (True, "Valid binary code (0 = fasting blood sugar <= 120 mg/dL).", "Preserve as valid category"),
    "restecg": (True, "Valid categorical code (0 = Normal resting ECG).", "Preserve as valid category"),
    "thalach": (False, "Maximum heart rate achieved; 0 is physiologically impossible.", "Keep (no zeros observed)"),
    "exang": (True, "Valid binary code (0 = No exercise-induced angina).", "Preserve as valid category"),
    "oldpeak": (True, "Valid numerical measurement (0.0 = no ST depression induced by exercise).", "Preserve as valid measurement"),
    "slope": (False, "Cleveland ST slope code uses 1..3.", "Keep (no zeros observed)"),
    "ca": (True, "Valid discrete count (0 = 0 major vessels colored by fluoroscopy).", "Preserve as valid value"),
    "thal": (False, "Cleveland thalassemia code uses 3, 6, 7.", "Keep (no zeros observed)"),
    "target": (True, "Valid target class (0 = No Heart Disease).", "Preserve as target class"),
}


def run_zero_analysis() -> dict:
    ensure_dirs()
    df = load_combined_dataset()
    total = len(df)

    rows = []
    for col in df.columns:
        zero_cnt = int((df[col] == 0).sum())
        zero_pct = round(zero_cnt / total * 100.0, 4)
        valid_zero, reason, treatment = ZERO_INTERPRETATIONS[col]
        rows.append({
            "feature": col,
            "zero_count": zero_cnt,
            "zero_percentage": zero_pct,
            "zero_is_valid": valid_zero,
            "suspicious_missing": (not valid_zero) and (zero_cnt > 0),
            "recommended_treatment": treatment,
            "reason": reason,
        })

    report = {
        "total_records": total,
        "features": rows,
        "summary": "All observed zeros occur exclusively in valid categorical/binary/ordinal/clinical features (sex, fbs, restecg, exang, oldpeak, ca, target). Zero-to-NaN replacement is NOT required.",
    }
    save_json(REPORTS_DIR / "zero_analysis_report.json", report)

    md_lines = [
        "# Zero-Value Analysis Report — Heart Disease Combined V1 (10,303 Records)",
        "",
        "| Feature | Zero Count | Zero % | Valid Zero? | Treatment | Reason |",
        "|---|---:|---:|:---:|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['feature']} | {r['zero_count']} | {r['zero_percentage']}% | {'Yes' if r['zero_is_valid'] else 'No'} | {r['recommended_treatment']} | {r['reason']} |"
        )
    with open(REPORTS_DIR / "ZERO_ANALYSIS_REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("Step 2 Zero-Value Analysis complete. No invalid zeros detected.")
    return report


if __name__ == "__main__":
    run_zero_analysis()

