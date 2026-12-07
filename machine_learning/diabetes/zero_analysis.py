"""
Zero-Value Analysis script for the PIMA Indians Diabetes dataset.

In the PIMA dataset, a value of 0 in certain physiological measurement columns
may represent an unrecorded measurement rather than a true zero. This script
counts and summarizes zero values across all columns without modifying the
original CSV, performing imputation, or training any ML models.
"""

from pathlib import Path
import sys
import pandas as pd

# Standard 9 column names for the headerless PIMA Indians Diabetes CSV dataset
PIMA_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome",
]

# Columns where 0 may indicate an unrecorded clinical measurement
UNRECORDED_ZERO_COLUMNS = {
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
}


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """
    Load the PIMA Diabetes CSV dataset in read-only mode.
    Assigns standard column names in memory if the CSV has no header row.
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at: {csv_path}\n"
            "Please place 'pima-indians-diabetes.csv' inside "
            "'machine_learning/diabetes/dataset/'."
        )

    first_row = pd.read_csv(csv_path, nrows=1, header=None)
    has_header = "Outcome" in first_row.iloc[0].astype(str).values

    if has_header:
        return pd.read_csv(csv_path)
    return pd.read_csv(csv_path, header=None, names=PIMA_COLUMNS)


def analyze_zero_values(csv_path: Path) -> None:
    """Count zeros, compute percentages, and flag unrecorded-measurement columns."""
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)

    # 1. Load the original dataset without modifying it
    df = load_dataset(csv_path)
    total_rows = len(df)

    # 2. Count zero values and percentage of zeros in every column
    rows_summary = []
    for column in df.columns:
        zero_count = int((df[column] == 0).sum())
        zero_percentage = round((zero_count / total_rows) * 100, 2)

        # Do NOT treat Pregnancies or Outcome zeros as missing
        if column in UNRECORDED_ZERO_COLUMNS:
            interpretation = "Zero may represent unrecorded measurement"
        elif column in ("Pregnancies", "Outcome"):
            interpretation = "Valid zero (not treated as missing)"
        else:
            interpretation = "Not flagged as unrecorded"

        rows_summary.append(
            {
                "Column": column,
                "Zero_Count": zero_count,
                "Zero_Percentage (%)": zero_percentage,
                "Interpretation": interpretation,
            }
        )

    # 3. Display the results in a clean Pandas DataFrame
    summary_df = pd.DataFrame(rows_summary)

    print("=" * 80)
    print("PIMA INDIANS DIABETES DATASET - ZERO VALUE ANALYSIS")
    print("=" * 80)
    print(f"Total rows analyzed: {total_rows}\n")
    print(summary_df.to_string(index=False))

    # 4. Highlight the columns where zero may represent an unrecorded measurement
    flagged_df = summary_df[summary_df["Column"].isin(UNRECORDED_ZERO_COLUMNS)]
    print("\n" + "-" * 80)
    print("COLUMNS WHERE ZERO MAY REPRESENT AN UNRECORDED MEASUREMENT")
    print("-" * 80)
    print(flagged_df[["Column", "Zero_Count", "Zero_Percentage (%)"]].to_string(index=False))

    print("\n" + "-" * 80)
    print("NOTES")
    print("-" * 80)
    print("- 'Pregnancies' = 0 and 'Outcome' = 0 are valid values and are NOT treated as missing.")
    print("- Original CSV was not modified; no imputation or model training was performed.")
    print("=" * 80)


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    dataset_path = script_dir / "dataset" / "pima-indians-diabetes.csv"

    try:
        analyze_zero_values(dataset_path)
    except FileNotFoundError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print(f"[ERROR] Unexpected issue during zero analysis: {error}", file=sys.stderr)
        sys.exit(1)
