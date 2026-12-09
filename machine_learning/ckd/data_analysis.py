"""
Exploratory Data Analysis (EDA) for the Chronic Kidney Disease (CKD) dataset.

Reads `machine_learning/ckd/dataset/kidney_disease.csv` in read-only mode
without modifying the dataset, performing preprocessing/scaling, or training
any ML models. Saves JSON report and EDA plots into `evaluation/`.
"""

import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CKD_DIR = Path(__file__).resolve().parent
DATASET_PATH = CKD_DIR / "dataset" / "kidney_disease.csv"
EVAL_DIR = CKD_DIR / "evaluation"

# Tokens that often represent missing values in raw UCI CKD CSVs
SUSPECT_TOKENS = {"?", "NA", "N/A", "na", "null", "NULL", "none", "None", ""}

# Abbreviated/uncertain column meanings to verify before preprocessing or UI display
UNCERTAIN_COLUMN_MEANINGS = {
    "id": "Row identifier (0..N-1), not a clinical predictor.",
    "bp": "Blood pressure (verify whether systolic or diastolic, and unit mmHg).",
    "sg": "Specific gravity of urine (discrete levels such as 1.005 - 1.025).",
    "al": "Albumin level code (0-5 ordinal scale — verify exact scale).",
    "su": "Sugar level code (0-5 ordinal scale — verify exact scale).",
    "rbc": "Red blood cells in urine ('normal' / 'abnormal').",
    "pc": "Pus cell in urine ('normal' / 'abnormal').",
    "pcc": "Pus cell clumps ('present' / 'notpresent').",
    "ba": "Bacteria ('present' / 'notpresent').",
    "bgr": "Blood glucose random (verify unit, typically mg/dL).",
    "bu": "Blood urea (verify unit, typically mg/dL).",
    "sc": "Serum creatinine (verify unit, typically mg/dL).",
    "sod": "Sodium (verify unit, typically mEq/L).",
    "pot": "Potassium (verify unit, typically mEq/L).",
    "hemo": "Hemoglobin (verify unit, typically gms).",
    "pcv": "Packed cell volume (stored as object if tab/question-mark tokens exist).",
    "wc": "White blood cell count (stored as object if tab/question-mark tokens exist).",
    "rc": "Red blood cell count (stored as object if tab/question-mark tokens exist).",
    "htn": "Hypertension ('yes' / 'no').",
    "dm": "Diabetes mellitus (check for leading/trailing whitespace or tabs).",
    "cad": "Coronary artery disease (check for leading/trailing whitespace or tabs).",
    "appet": "Appetite ('good' / 'poor').",
    "pe": "Pedal edema ('yes' / 'no').",
    "ane": "Anemia ('yes' / 'no').",
    "classification": "Target column (check for inconsistent whitespace/tab labels like 'ckd\\t').",
}


def run_ckd_eda() -> None:
    """Execute full read-only EDA on kidney_disease.csv."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at: {DATASET_PATH}")

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    orig_stat = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime)

    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)

    df = pd.read_csv(DATASET_PATH)
    rows, cols = df.shape
    target_col = "classification"

    print("=" * 88)
    print("CHRONIC KIDNEY DISEASE (CKD) DATASET - EXPLORATORY DATA ANALYSIS")
    print("=" * 88)
    print(f"Dataset path : {DATASET_PATH}")
    print(f"1. Shape     : {rows} rows x {cols} columns\n")

    print("2. Column Names (original):")
    for idx, col in enumerate(df.columns, start=1):
        print(f"  {idx:>2}. {col}")

    print("\n3. Data Types:")
    print(df.dtypes)

    # 4 & 5. Target column and raw class distribution (preserving raw labels)
    raw_target_counts = df[target_col].value_counts(dropna=False)
    raw_target_pct = (df[target_col].value_counts(normalize=True, dropna=False) * 100).round(2)
    print(f"\n4-5. Target Column ('{target_col}') Raw Class Distribution:")
    for label, count in raw_target_counts.items():
        print(f"  {repr(label)}: {count} rows ({raw_target_pct[label]}%)")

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
    missing_df = pd.DataFrame(missing_rows).sort_values(
        by="Total_Missing", ascending=False
    )
    print("\n6. Missing Values & Percentages (sorted highest first):")
    print(missing_df.to_string(index=False))

    # 7. Duplicate records (full rows + excluding 'id')
    dup_full = int(df.duplicated().sum())
    dup_no_id = int(df.drop(columns=["id"]).duplicated().sum()) if "id" in df.columns else dup_full
    print(f"\n7. Duplicate Records: {dup_full} (full rows) | {dup_no_id} (excluding 'id')")

    # 8. Numerical vs categorical features (exclude id and target)
    feature_cols = [c for c in df.columns if c not in ("id", target_col)]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]

    print("\n8. Feature Type Breakdown (excluding 'id' and target):")
    print(f"  Numeric Dtype Columns ({len(numeric_cols)}): {numeric_cols}")
    print(f"  Object/Categorical Dtype Columns ({len(categorical_cols)}): {categorical_cols}")

    # 9. Descriptive statistics
    print("\n9. Descriptive Statistics (Numeric Columns):")
    num_desc = df.describe().round(3)
    print(num_desc)

    print("\n   Descriptive Statistics (Object/Categorical Columns):")
    cat_desc = df.select_dtypes(include="object").describe()
    print(cat_desc)

    # 10. Unusual values, inconsistent labels, numeric-as-object columns
    quality_issues = []
    for col in df.columns:
        if df[col].dtype == object:
            non_null = df[col].dropna().astype(str)
            unique_raw = sorted(non_null.unique().tolist())
            ws_count = int((non_null != non_null.str.strip()).sum())
            tab_count = int(non_null.str.contains(r"\t", regex=True).sum())
            qmark_count = int((non_null.str.strip() == "?").sum())

            # Check if an object column actually contains numeric values (e.g., pcv, wc, rc)
            coerced = pd.to_numeric(non_null.str.strip(), errors="coerce")
            numeric_like_count = int(coerced.notnull().sum())
            if numeric_like_count > 0 and numeric_like_count >= len(non_null) * 0.5:
                non_numeric_examples = sorted(
                    non_null[coerced.isnull()].unique().tolist()
                )
                quality_issues.append(
                    f"Column '{col}' is stored as object/string despite numeric values "
                    f"(non-numeric tokens: {non_numeric_examples}, tabs: {tab_count}, whitespace: {ws_count})."
                )
            elif ws_count > 0 or tab_count > 0 or qmark_count > 0 or len(unique_raw) > 5:
                quality_issues.append(
                    f"Column '{col}' raw labels={unique_raw} (whitespace issues: {ws_count}, tabs: {tab_count}, '?': {qmark_count})."
                )
        else:
            zero_cnt = int((df[col] == 0).sum())
            neg_cnt = int((df[col] < 0).sum())
            if neg_cnt > 0:
                quality_issues.append(f"Numeric column '{col}' has {neg_cnt} negative values.")
            if zero_cnt > 0 and col != "id":
                quality_issues.append(
                    f"Numeric column '{col}' has {zero_cnt} zero values (retained as observed; not assumed missing)."
                )

    print("\n10. Unusual Values, Inconsistent Labels & Data-Quality Issues:")
    for issue in quality_issues:
        print(f"  - {issue}")

    print("\nUncertain/Abbreviated Column Meanings (Verify Before Preprocessing/UI):")
    for col, desc in UNCERTAIN_COLUMN_MEANINGS.items():
        print(f"  - {col}: {desc}")

    # Visualizations
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    labels_for_plot = [repr(k) for k in raw_target_counts.index]
    ax.bar(labels_for_plot, raw_target_counts.values, color="#0f766e")
    ax.set_title("CKD Target Distribution (Raw Labels)")
    ax.set_xlabel("Raw 'classification' Label")
    ax.set_ylabel("Record Count")
    for i, v in enumerate(raw_target_counts.values):
        ax.text(i, v + 3, str(v), ha="center", fontweight="bold")
    fig.tight_layout()
    target_plot_path = EVAL_DIR / "ckd_target_distribution.png"
    fig.savefig(target_plot_path, dpi=150)
    plt.close(fig)

    missing_plot_df = missing_df[missing_df["Total_Missing"] > 0].sort_values(
        by="Missing_Pct (%)", ascending=True
    )
    if not missing_plot_df.empty:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(missing_plot_df["Column"], missing_plot_df["Missing_Pct (%)"], color="#d97706")
        ax.set_title("CKD Missing Values Percentage by Column")
        ax.set_xlabel("Missing Percentage (%)")
        fig.tight_layout()
        missing_plot_path = EVAL_DIR / "ckd_missing_values.png"
        fig.savefig(missing_plot_path, dpi=150)
        plt.close(fig)

    # Save structured JSON report
    report = {
        "dataset": DATASET_PATH.name,
        "shape": {"rows": int(rows), "columns": int(cols)},
        "column_names": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "target_column": target_col,
        "raw_target_distribution": {
            repr(k): {"count": int(v), "percentage": float(raw_target_pct[k])}
            for k, v in raw_target_counts.items()
        },
        "missing_values": missing_rows,
        "duplicate_rows_full": dup_full,
        "duplicate_rows_excluding_id": dup_no_id,
        "features": {
            "numeric_dtype_columns": numeric_cols,
            "object_dtype_columns": categorical_cols,
        },
        "descriptive_statistics_numeric": json.loads(num_desc.to_json()),
        "descriptive_statistics_categorical": json.loads(cat_desc.to_json()),
        "data_quality_issues": quality_issues,
        "uncertain_column_meanings": UNCERTAIN_COLUMN_MEANINGS,
    }
    report_path = EVAL_DIR / "ckd_eda_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    unchanged = (DATASET_PATH.stat().st_size, DATASET_PATH.stat().st_mtime) == orig_stat
    print("\n" + "-" * 88)
    print(f"Saved EDA report : {report_path}")
    print(f"Original CSV unchanged: {unchanged}")
    print("=" * 88)


if __name__ == "__main__":
    try:
        run_ckd_eda()
    except Exception as error:
        print(f"[ERROR] CKD EDA failed: {error}", file=sys.stderr)
        sys.exit(1)
