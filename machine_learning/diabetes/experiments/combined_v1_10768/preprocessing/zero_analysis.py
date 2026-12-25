"""
Step 2: Zero-Value Analysis for Diabetes Combined Dataset (Version 1).
Does NOT modify the source CSV or assume Pregnancies/Outcome zeros are missing.
"""

import json
from pathlib import Path
import pandas as pd

EXP_DIR = Path(__file__).resolve().parents[1]
DIABETES_DIR = EXP_DIR.parents[1]
COMBINED_CSV = DIABETES_DIR / "dataset" / "diabetes_dataset_10768.csv"
REPORTS_DIR = EXP_DIR / "reports"

UNRECORDED_ZERO_COLS = {"Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"}


def df_to_md(frame: pd.DataFrame) -> str:
    headers = [str(c) for c in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, r in frame.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def run_zero_analysis() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    orig_stat = (COMBINED_CSV.stat().st_size, COMBINED_CSV.stat().st_mtime)

    df = pd.read_csv(COMBINED_CSV)
    total = len(df)
    rows = []

    for col in df.columns:
        z_cnt = int((df[col] == 0).sum())
        z_pct = round((z_cnt / total) * 100, 2)
        if col in UNRECORDED_ZERO_COLS:
            interp = "Unrecorded/biologically invalid zero -> convert to NaN"
            action = "Convert 0 to NaN and impute (train-only)"
        elif col in ("Pregnancies", "Outcome"):
            interp = "Valid zero value"
            action = "Preserve 0"
        else:
            interp = "No zeros expected/observed" if z_cnt == 0 else "Inspect"
            action = "Preserve"
        rows.append(
            {
                "column": col,
                "zero_count": z_cnt,
                "zero_percentage": z_pct,
                "interpretation": interp,
                "recommended_action": action,
            }
        )

    out_df = pd.DataFrame(rows)
    print("=" * 84)
    print("COMBINED DIABETES V1 - STEP 2: ZERO-VALUE ANALYSIS")
    print("=" * 84)
    print(out_df.to_string(index=False))

    with open(REPORTS_DIR / "zero_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump({"dataset": COMBINED_CSV.name, "total_rows": total, "columns": rows}, f, indent=2)

    md = [
        "# Step 2: Zero-Value Analysis — Combined Diabetes Dataset (Version 1)",
        "",
        f"- **Dataset:** `{COMBINED_CSV.name}` (`{total}` rows)",
        "- **Rule:** Preserve valid zeros in `Pregnancies` and `Outcome`; treat physiological zeros in `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` as unrecorded (`NaN`).",
        "",
        df_to_md(out_df),
    ]
    with open(REPORTS_DIR / "ZERO_ANALYSIS_REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    unchanged = (COMBINED_CSV.stat().st_size, COMBINED_CSV.stat().st_mtime) == orig_stat
    print(f"CSV unchanged: {unchanged}")
    print("=" * 84)


if __name__ == "__main__":
    run_zero_analysis()
