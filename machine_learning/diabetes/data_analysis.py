"""
Exploratory Data Analysis (EDA) script for the PIMA Indians Diabetes dataset.

This script reads the raw CSV dataset without modifying it and prints
basic structural, statistical, and data-quality information.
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


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """
    Step 1: Load the PIMA Diabetes CSV dataset from the dataset folder.
    Checks whether the file exists and handles missing-file errors clearly.
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at: {csv_path}\n"
            "Please place 'pima-indians-diabetes.csv' inside "
            "'machine_learning/diabetes/dataset/'."
        )

    # Read only the first row to check if the CSV already has column headers
    first_row = pd.read_csv(csv_path, nrows=1, header=None)
    has_header = "Outcome" in first_row.iloc[0].astype(str).values

    if has_header:
        df = pd.read_csv(csv_path)
    else:
        # Assign standard column names in memory without modifying the original CSV
        df = pd.read_csv(csv_path, header=None, names=PIMA_COLUMNS)

    return df


def analyze_diabetes_dataset(csv_path: Path) -> None:
    """Run all exploratory data analysis steps and print a clear report."""
    # Ensure wide tables print cleanly in the terminal without wrapping
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 120)

    # 1. Load the dataset
    print("=" * 70)
    print("PIMA INDIANS DIABETES DATASET - EXPLORATORY DATA ANALYSIS")
    print("=" * 70)
    print(f"Loading dataset from: {csv_path}\n")
    df = load_dataset(csv_path)

    # 2. Display the first five records
    print("-" * 70)
    print("1. FIRST FIVE RECORDS (df.head())")
    print("-" * 70)
    print(df.head(), "\n")

    # 3. Display the dataset shape
    rows, cols = df.shape
    print("-" * 70)
    print("2. DATASET SHAPE")
    print("-" * 70)
    print(f"Rows: {rows}, Columns: {cols}\n")

    # 4. Display all column names
    print("-" * 70)
    print("3. COLUMN NAMES")
    print("-" * 70)
    for idx, col in enumerate(df.columns, start=1):
        print(f"  {idx}. {col}")
    print()

    # 5. Display column data types
    print("-" * 70)
    print("4. COLUMN DATA TYPES (df.dtypes)")
    print("-" * 70)
    print(df.dtypes, "\n")

    # 6. Display statistical information
    print("-" * 70)
    print("5. STATISTICAL SUMMARY (df.describe())")
    print("-" * 70)
    print(df.describe().round(3), "\n")

    # 7. Count missing values in each column
    missing_counts = df.isnull().sum()
    total_missing = int(missing_counts.sum())
    print("-" * 70)
    print("6. MISSING VALUES PER COLUMN")
    print("-" * 70)
    print(missing_counts)
    print(f"Total missing (NaN/null) values: {total_missing}\n")

    # 8. Display the target variable distribution using the 'Outcome' column
    print("-" * 70)
    print("7. TARGET VARIABLE DISTRIBUTION ('Outcome')")
    print("-" * 70)
    outcome_counts = df["Outcome"].value_counts().sort_index()
    outcome_pct = (df["Outcome"].value_counts(normalize=True).sort_index() * 100).round(2)
    for label in outcome_counts.index:
        meaning = "No Diabetes (0)" if label == 0 else "Diabetes (1)"
        print(f"  {meaning}: {outcome_counts[label]} records ({outcome_pct[label]}%)")
    print()

    # 9. Check for duplicate rows
    duplicate_count = int(df.duplicated().sum())
    print("-" * 70)
    print("8. DUPLICATE ROWS CHECK")
    print("-" * 70)
    print(f"Duplicate rows found: {duplicate_count}\n")

    # 10. Display a clear summary of the dataset
    print("=" * 70)
    print("9. DATASET SUMMARY")
    print("=" * 70)
    print(f"- Total samples          : {rows}")
    print(f"- Total features         : {cols - 1} input features + 1 target ('Outcome')")
    print(f"- Explicit missing cells : {total_missing}")
    print(f"- Duplicate rows         : {duplicate_count}")
    if 0 in outcome_counts and 1 in outcome_counts:
        print(
            f"- Class balance          : {outcome_counts[0]} negative ({outcome_pct[0]}%) "
            f"vs {outcome_counts[1]} positive ({outcome_pct[1]}%)"
        )
    print("- Original CSV status    : Unmodified (read-only analysis)")
    print("=" * 70)


if __name__ == "__main__":
    # Build the dataset path relative to this script's location
    script_dir = Path(__file__).resolve().parent
    dataset_path = script_dir / "dataset" / "pima-indians-diabetes.csv"

    try:
        analyze_diabetes_dataset(dataset_path)
    except FileNotFoundError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print(f"[ERROR] Unexpected issue while analyzing dataset: {error}", file=sys.stderr)
        sys.exit(1)
