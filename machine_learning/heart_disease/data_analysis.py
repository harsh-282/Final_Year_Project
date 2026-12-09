"""
Exploratory Data Analysis (EDA) for the Heart Disease Cleveland dataset.

Reads `machine_learning/heart_disease/dataset/heart_disease_cleveland.csv`
in read-only mode without modifying the dataset, performing preprocessing/scaling,
or training any ML models. Saves JSON report and EDA plots into `evaluation/`.
"""

import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HEART_DIR = Path(__file__).resolve().parent
DATASET_PATH = HEART_DIR / "dataset" / "heart_disease_cleveland.csv"
EVAL_DIR = HEART_DIR / "evaluation"

# Non-standard missing tokens sometimes found in UCI datasets
SUSPECT_TOKENS = {"?", "NA", "N/A", "na", "null", "NULL", "none", "None", ""}

# Column descriptions and items whose exact encoding/units should be verified
UNCERTAIN_COLUMN_MEANINGS = {
    "cp": "Chest pain type numeric code (exact category mapping 1-4 should be verified against dataset documentation).",
    "restecg": "Resting ECG numeric code (0, 1, 2 category meanings should be verified).",
    "slope": "Slope of peak exercise ST segment code (1, 2, 3 meanings should be verified).",
    "ca": "Number of major vessels colored by fluoroscopy (verify valid range and any missing/unknown codes).",
    "thal": "Thalassemia numeric code (e.g., 3, 6, 7 — verify exact clinical label mapping).",
    "target": "Target column (verify whether 0/1 is binary presence or collapsed from UCI 0-4 severity grades).",
}


def run_heart_eda() -> None:
    """Execute full read-only EDA on heart_disease_cleveland.csv."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at: {DATASET_PATH}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    orig_stat = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)

    df = pd.read_csv(DATASET_PATH)
    rows, cols = df.shape
    target_col = "target"

    print("=" * 84)
    print("HEART DISEASE (CLEVELAND) DATASET - EXPLORATORY DATA ANALYSIS")
    print("=" * 84)
    print(f"Dataset path : {DATASET_PATH}")
    print(f"1. Shape     : {rows} rows x {cols} columns\n")

    print("2. Column Names (original):")
    for idx, col in enumerate(df.columns, start=1):
        print(f"  {idx:>2}. {col}")

    print("\n3. Data Types:")
    print(df.dtypes)

    # 4 & 5. Target column and distribution
    target_counts = df[target_col].value_counts(dropna=False).sort_index()
    target_pct = (df[target_col].value_counts(normalize=True, dropna=False).sort_index() * 100).round(2)
    print(f"\n4-5. Target Column ('{target_col}') Distribution:")
    for label, count in target_counts.items():
        print(f"  Class {label}: {count} rows ({target_pct[label]}%)")

    # 6. Missing values (explicit NaN + suspect string tokens)
    missing_rows = []
    for col in df.columns:
        nan_count = int(df[col].isnull().sum())
        token_count = 0
        if df[col].dtype == object:
            stripped = df[col].dropna().astype(str).str.strip()
            token_count = int(stripped.isin(SUSPECT_TOKENS).sum())
        total_miss = nan_count + token_count
        missing_rows.append(
            {
                "Column": col,
                "NaN_Count": nan_count,
                "Suspect_Token_Count": token_count,
                "Total_Missing": total_miss,
                "Missing_Pct (%)": round((total_miss / rows) * 100, 2),
            }
        )
    missing_df = pd.DataFrame(missing_rows)
    print("\n6. Missing Values & Percentages:")
    print(missing_df.to_string(index=False))

    # 7. Duplicate records
    dup_count = int(df.duplicated().sum())
    print(f"\n7. Duplicate Records: {dup_count}")

    # 8. Numerical vs categorical features (exclude target)
    feature_cols = [c for c in df.columns if c != target_col]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    object_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    low_card_numeric = [c for c in numeric_cols if df[c].nunique(dropna=True) <= 6]
    continuous_numeric = [c for c in numeric_cols if c not in low_card_numeric]

    print("\n8. Feature Type Breakdown (excluding target):")
    print(f"  Continuous/Discrete Numeric ({len(continuous_numeric)}): {continuous_numeric}")
    print(f"  Low-Cardinality Encoded Numeric ({len(low_card_numeric)}): {low_card_numeric}")
    print(f"  Object/String Columns ({len(object_cols)}): {object_cols}")

    # 9. Descriptive statistics
    print("\n9. Descriptive Statistics (Numeric Columns):")
    desc_df = df.describe().round(3)
    print(desc_df)

    # 10. Unusual values, inconsistent labels & data-quality notes
    # Note: zero values are NOT assumed to be missing.
    quality_notes = []
    for col in df.columns:
        if df[col].dtype == object:
            vals = df[col].dropna().astype(str)
            ws_issues = int((vals != vals.str.strip()).sum())
            unique_vals = sorted(vals.unique().tolist())
            quality_notes.append(
                f"Object column '{col}' unique values: {unique_vals} (whitespace issues: {ws_issues})"
            )
        else:
            zero_cnt = int((df[col] == 0).sum())
            neg_cnt = int((df[col] < 0).sum())
            if neg_cnt > 0:
                quality_notes.append(f"Column '{col}' has {neg_cnt} negative values.")
            if zero_cnt > 0 and col != target_col:
                quality_notes.append(
                    f"Column '{col}' has {zero_cnt} zero values (retained as valid/observed; not assumed missing)."
                )

    print("\n10. Data Quality & Unusual Value Observations:")
    for note in quality_notes:
        print(f"  - {note}")

    print("\nUncertain Column Meanings (Verify Before Preprocessing/UI):")
    for col, desc in UNCERTAIN_COLUMN_MEANINGS.items():
        print(f"  - {col}: {desc}")

    # Visualizations
    fig, ax = plt.subplots(figsize=(6, 4.5))
    target_counts.plot(kind="bar", ax=ax, color=["#0f766e", "#b91c1c"][: len(target_counts)])
    ax.set_title("Heart Disease Target Distribution")
    ax.set_xlabel("Target Class")
    ax.set_ylabel("Record Count")
    ax.tick_params(axis="x", rotation=0)
    for i, v in enumerate(target_counts.values):
        ax.text(i, v + 2, str(v), ha="center", fontweight="bold")
    fig.tight_layout()
    target_plot_path = EVAL_DIR / "heart_target_distribution.png"
    fig.savefig(target_plot_path, dpi=150)
    plt.close(fig)

    # Plot histograms of continuous numeric features
    if continuous_numeric:
        n_cols = 3
        n_rows = (len(continuous_numeric) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 3.6 * n_rows))
        axes_flat = axes.flatten() if hasattr(axes, "flatten") else [axes]
        for idx, col in enumerate(continuous_numeric):
            df[col].dropna().plot(kind="hist", bins=20, ax=axes_flat[idx], color="#0284c7", edgecolor="white")
            axes_flat[idx].set_title(col)
            axes_flat[idx].set_xlabel("")
        for j in range(len(continuous_numeric), len(axes_flat)):
            axes_flat[j].axis("off")
        fig.suptitle("Heart Disease Continuous Feature Distributions", y=1.02)
        fig.tight_layout()
        dist_plot_path = EVAL_DIR / "heart_numeric_distributions.png"
        fig.savefig(dist_plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    # Save structured JSON report
    report = {
        "dataset": DATASET_PATH.name,
        "shape": {"rows": int(rows), "columns": int(cols)},
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "target_column": target_col,
        "target_distribution": {
            str(k): {"count": int(v), "percentage": float(target_pct[k])}
            for k, v in target_counts.items()
        },
        "missing_values": missing_rows,
        "duplicate_rows": dup_count,
        "features": {
            "continuous_or_discrete_numeric": continuous_numeric,
            "low_cardinality_numeric_codes": low_card_numeric,
            "object_columns": object_cols,
        },
        "descriptive_statistics": json.loads(desc_df.to_json()),
        "data_quality_notes": quality_notes,
        "uncertain_column_meanings": UNCERTAIN_COLUMN_MEANINGS,
    }
    report_path = EVAL_DIR / "heart_eda_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    unchanged = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime) == orig_stat
    print("\n" + "-" * 84)
    print(f"Saved EDA report : {report_path}")
    print(f"Original CSV unchanged: {unchanged}")
    print("=" * 84)


if __name__ == "__main__":
    try:
        run_heart_eda()
    except Exception as error:
        print(f"[ERROR] Heart Disease EDA failed: {error}", file=sys.stderr)
        sys.exit(1)
