"""
Step 1: Exploratory Data Analysis (EDA) for Diabetes Combined Dataset (Version 1).

Reads `machine_learning/diabetes/dataset/diabetes_dataset_10768.csv` read-only
and compares provenance/overlap against `pima-indians-diabetes.csv` (768 rows).
Generates `reports/eda_report.json`, `reports/EDA_REPORT.md`, `dataset_info.json`,
and 4 EDA plots in `evaluation/plots/`.
"""

import json
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parents[1]
DIABETES_DIR = EXP_DIR.parents[1]
COMBINED_CSV = DIABETES_DIR / "dataset" / "diabetes_dataset_10768.csv"
ORIGINAL_CSV = DIABETES_DIR / "dataset" / "pima-indians-diabetes.csv"
REPORTS_DIR = EXP_DIR / "reports"
PLOTS_DIR = EXP_DIR / "evaluation" / "plots"

EXPECTED_FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET_COL = "Outcome"
PIMA_COLUMNS = EXPECTED_FEATURES + [TARGET_COL]


def df_to_md(frame: pd.DataFrame, include_index: bool = True) -> str:
    df_fmt = frame.reset_index() if include_index else frame.copy()
    headers = [str(c) for c in df_fmt.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, r in df_fmt.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def run_eda() -> None:
    if not COMBINED_CSV.exists():
        raise FileNotFoundError(f"Combined dataset not found: {COMBINED_CSV}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    orig_stat = (COMBINED_CSV.stat().st_size, COMBINED_CSV.stat().st_mtime)

    df = pd.read_csv(COMBINED_CSV)
    rows, cols = df.shape

    # Verify exact schema & order
    actual_cols = list(df.columns)
    assert actual_cols == PIMA_COLUMNS, f"Unexpected columns: {actual_cols}"

    # Target distribution
    target_counts = df[TARGET_COL].value_counts(dropna=False).sort_index()
    target_pct = (df[TARGET_COL].value_counts(normalize=True, dropna=False).sort_index() * 100).round(2)

    # Descriptive stats including median
    desc = df.describe().T
    desc["median"] = df.median(numeric_only=True)
    desc_cols = ["count", "mean", "median", "std", "min", "25%", "50%", "75%", "max"]
    desc = desc[desc_cols].round(4)

    # Missing values & duplicates
    missing_counts = {col: int(df[col].isnull().sum()) for col in df.columns}
    dup_full = int(df.duplicated().sum())
    dup_features = int(df[EXPECTED_FEATURES].duplicated().sum())

    # IQR outlier counts per feature
    iqr_outliers = {}
    for col in EXPECTED_FEATURES:
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        cnt = int(((df[col] < lower) | (df[col] > upper)).sum())
        iqr_outliers[col] = {"count": cnt, "pct": round((cnt / rows) * 100, 2), "bounds": [round(float(lower), 3), round(float(upper), 3)]}

    # Check overlap with original 768-record PIMA CSV
    overlap_info = {"checked": False}
    if ORIGINAL_CSV.exists():
        pima_df = pd.read_csv(ORIGINAL_CSV, header=None, names=PIMA_COLUMNS)
        pima_tuples = set(pima_df.round(6).itertuples(index=False, name=None))
        comb_tuples = list(df.round(6).itertuples(index=False, name=None))
        exact_matches = sum(1 for row in comb_tuples if row in pima_tuples)
        first_768_equal = df.iloc[:768].round(6).equals(pima_df.round(6))

        extra_df = df.iloc[768:]
        extra_target = extra_df[TARGET_COL].value_counts().sort_index().to_dict()
        overlap_info = {
            "checked": True,
            "original_pima_rows": int(len(pima_df)),
            "first_768_rows_identical_to_pima": bool(first_768_equal),
            "combined_rows_matching_pima_set": int(exact_matches),
            "additional_rows_count": int(len(extra_df)),
            "additional_rows_target_counts": {str(k): int(v) for k, v in extra_target.items()},
        }

    corr_matrix = df.corr(numeric_only=True).round(4)

    # Plots
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(["No Diabetes (0)", "Diabetes (1)"], target_counts.values, color=["#0f766e", "#b91c1c"])
    ax.set_title(f"Combined Diabetes Target Distribution (n={rows})")
    ax.set_ylabel("Record Count")
    for b, cnt, pct in zip(bars, target_counts.values, target_pct.values):
        ax.text(b.get_x() + b.get_width() / 2, cnt + 80, f"{cnt}\n({pct}%)", ha="center", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "target_distribution.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    for ax, col in zip(axes.flatten(), EXPECTED_FEATURES):
        df[col].plot(kind="hist", bins=25, ax=ax, color="#0284c7", edgecolor="white")
        ax.set_title(col)
        ax.set_xlabel("")
    fig.suptitle("Combined Diabetes Dataset — Feature Histograms", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "feature_histograms.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    for ax, col in zip(axes.flatten(), EXPECTED_FEATURES):
        ax.boxplot(df[col].dropna(), vert=True)
        ax.set_title(col)
        ax.set_xticks([])
    fig.suptitle("Combined Diabetes Dataset — Feature Box Plots (Outlier Inspection)", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "feature_boxplots.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(corr_matrix.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(df.columns)))
    ax.set_yticks(range(len(df.columns)))
    ax.set_xticklabels(df.columns, rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(df.columns, fontsize=8.5)
    for i in range(len(df.columns)):
        for j in range(len(df.columns)):
            ax.text(j, i, f"{corr_matrix.values[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Combined Diabetes Dataset — Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    eda_payload = {
        "dataset": COMBINED_CSV.name,
        "shape": {"rows": int(rows), "columns": int(cols)},
        "columns": actual_cols,
        "dtypes": {c: str(dt) for c, dt in df.dtypes.items()},
        "target_column": TARGET_COL,
        "target_distribution": {
            str(k): {"count": int(v), "percentage": float(target_pct[k])}
            for k, v in target_counts.items()
        },
        "missing_values": missing_counts,
        "duplicate_rows_full": dup_full,
        "duplicate_rows_features_only": dup_features,
        "iqr_outliers": iqr_outliers,
        "descriptive_statistics": json.loads(desc.to_json(orient="index")),
        "correlation_with_outcome": corr_matrix[TARGET_COL].to_dict(),
        "provenance_overlap_with_pima_768": overlap_info,
    }

    with open(REPORTS_DIR / "eda_report.json", "w", encoding="utf-8") as f:
        json.dump(eda_payload, f, indent=2)
    with open(EXP_DIR / "dataset_info.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_filename": COMBINED_CSV.name,
                "dataset_path": str(COMBINED_CSV.relative_to(DIABETES_DIR.parents[1])),
                "rows": int(rows),
                "columns": int(cols),
                "feature_order": EXPECTED_FEATURES,
                "target_column": TARGET_COL,
                "target_mapping": {"0": "No Diabetes", "1": "Diabetes"},
                "target_distribution": eda_payload["target_distribution"],
                "provenance_overlap_with_pima_768": overlap_info,
            },
            f,
            indent=2,
        )

    md_lines = [
        "# Step 1: Exploratory Data Analysis — Combined Diabetes Dataset (Version 1)",
        "",
        f"- **Dataset:** `{COMBINED_CSV.name}` (`{rows}` rows × `{cols}` columns)",
        f"- **Features (`8`):** `{', '.join(EXPECTED_FEATURES)}`",
        f"- **Target (`Outcome`):** `0` = No Diabetes (`{target_counts[0]}`, `{target_pct[0]}%`), `1` = Diabetes (`{target_counts[1]}`, `{target_pct[1]}%`)",
        f"- **Explicit Missing Values:** `{sum(missing_counts.values())}`",
        f"- **Duplicate Rows:** `{dup_full}` full-row duplicates (`{dup_features}` feature-only duplicates)",
        f"- **Provenance Check:** First 768 rows identical to `pima-indians-diabetes.csv`: `{overlap_info.get('first_768_rows_identical_to_pima')}` (overlap count = `{overlap_info.get('combined_rows_matching_pima_set')}` rows; `{overlap_info.get('additional_rows_count')}` additional rows).",
        "",
        "## Descriptive Statistics",
        "",
        df_to_md(desc, include_index=True),
        "",
        "## Correlation with `Outcome`",
        "",
        "\n".join(f"- `{k}`: `{v:.4f}`" for k, v in corr_matrix[TARGET_COL].items() if k != TARGET_COL),
    ]
    with open(REPORTS_DIR / "EDA_REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    unchanged = (COMBINED_CSV.stat().st_size, COMBINED_CSV.stat().st_mtime) == orig_stat
    print("=" * 84)
    print("COMBINED DIABETES V1 - STEP 1: EDA SUMMARY")
    print("=" * 84)
    print(f"Shape        : {rows} rows x {cols} columns")
    print(f"Target       : 0={target_counts[0]} ({target_pct[0]}%), 1={target_counts[1]} ({target_pct[1]}%)")
    print(f"Duplicates   : {dup_full} full rows | {dup_features} feature-only")
    print(f"PIMA Overlap : first_768_identical={overlap_info.get('first_768_rows_identical_to_pima')}, matches={overlap_info.get('combined_rows_matching_pima_set')}")
    print(f"CSV unchanged: {unchanged}")
    print("=" * 84)


if __name__ == "__main__":
    run_eda()
