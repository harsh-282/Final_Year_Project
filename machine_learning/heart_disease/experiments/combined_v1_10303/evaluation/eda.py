"""
Step 1: Exploratory Data Analysis (EDA) for Heart Disease Combined V1 (10,303 records).
Generates eda_report.json, EDA_REPORT.md, and visualizations in evaluation/plots/.
Does NOT modify the original CSV.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import (
    PLOTS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    ensure_dirs,
    load_combined_dataset,
    load_config,
    safe_path,
    save_json,
)


def run_eda() -> dict:
    ensure_dirs()
    cfg = load_config()
    df = load_combined_dataset()
    orig_df = pd.read_csv(PROJECT_ROOT / cfg["original_dataset_relative_path"])

    num_cols = cfg["numerical_features"]
    cat_cols = cfg["ordinal_binary_features"] + cfg["nominal_features"]
    target_col = cfg["target_column"]

    # Overlap check against original 303-record Cleveland dataset
    non_null_matches = int(len(pd.merge(orig_df.dropna(), df.dropna(), how="inner")))

    target_counts = {str(k): int(v) for k, v in df[target_col].value_counts().sort_index().items()}
    total_rows = len(df)
    target_pct = {k: round(v / total_rows * 100.0, 2) for k, v in target_counts.items()}

    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    missing_pct = {col: round(cnt / total_rows * 100.0, 4) for col, cnt in missing_counts.items()}

    # Descriptive stats for numerical features
    desc_stats = {}
    outliers_iqr = {}
    for col in num_cols:
        s = df[col].dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers_iqr[col] = int(((s < lower) | (s > upper)).sum())
        desc_stats[col] = {
            "count": int(s.count()),
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }

    cat_distributions = {}
    for col in cat_cols:
        vc = df[col].value_counts(dropna=False).sort_index()
        cat_distributions[col] = {
            ("NaN" if pd.isna(k) else str(int(k) if float(k).is_integer() else k)): int(v)
            for k, v in vc.items()
        }

    corr_with_target = {
        col: round(float(df[col].corr(df[target_col])), 4)
        for col in cfg["feature_order"]
    }

    report = {
        "experiment": cfg["experiment_name"],
        "dataset_path": cfg["dataset_relative_path"],
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": list(df.columns),
        "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
        "numerical_features": num_cols,
        "categorical_features": cat_cols,
        "target_distribution": target_counts,
        "target_percentages": target_pct,
        "missing_counts": missing_counts,
        "missing_percentages": missing_pct,
        "duplicate_rows": int(df.duplicated().sum()),
        "exact_non_null_overlap_with_cleveland_303": non_null_matches,
        "descriptive_statistics": desc_stats,
        "iqr_outlier_counts": outliers_iqr,
        "categorical_distributions": cat_distributions,
        "pearson_correlation_with_target": corr_with_target,
    }
    save_json(REPORTS_DIR / "eda_report.json", report)

    # 1. Target Distribution Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["No Heart Disease (0)", "Heart Disease (1)"]
    counts = [target_counts.get("0", 0), target_counts.get("1", 0)]
    bars = ax.bar(labels, counts, color=["#0d9488", "#dc2626"], width=0.5)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, c + 100, f"{c} ({c/total_rows*100:.1f}%)", ha="center", fontweight="bold")
    ax.set_title("Heart Disease Combined V1 (n=10,303) — Target Distribution")
    ax.set_ylabel("Record Count")
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_target.png"), dpi=150)
    plt.close()

    # 2. Numerical Histograms
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.flatten()
    for idx, col in enumerate(num_cols):
        axes[idx].hist(df[col].dropna(), bins=25, color="#2563eb", edgecolor="white", alpha=0.85)
        axes[idx].set_title(f"{col} Distribution")
        axes[idx].set_xlabel(col)
        axes[idx].set_ylabel("Frequency")
    axes[-1].axis("off")
    plt.suptitle("Numerical Feature Histograms (Combined V1, n=10,303)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_histograms.png"), dpi=150)
    plt.close()

    # 3. Box Plots by Target
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes = axes.flatten()
    for idx, col in enumerate(num_cols):
        sns.boxplot(x=target_col, y=col, data=df, ax=axes[idx], palette=["#0d9488", "#dc2626"])
        axes[idx].set_title(f"{col} by Target")
    axes[-1].axis("off")
    plt.suptitle("Numerical Features by Heart Disease Target", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_boxplots.png"), dpi=150)
    plt.close()

    # 4. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(11, 9))
    corr_mat = df.corr(numeric_only=True)
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Heatmap (Combined V1, n=10,303)")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_corr.png"), dpi=150)
    plt.close()

    # 5. Categorical Distributions
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    axes = axes.flatten()
    for idx, col in enumerate(cat_cols):
        vc = df[col].value_counts(dropna=False).sort_index()
        x_labels = ["NaN" if pd.isna(k) else str(int(k)) for k in vc.index]
        axes[idx].bar(x_labels, vc.values, color="#475569")
        axes[idx].set_title(f"{col} Distribution")
    plt.suptitle("Categorical & Discrete Feature Distributions", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_categorical.png"), dpi=150)
    plt.close()

    # Markdown report
    md_lines = [
        "# EDA Report — Heart Disease Combined V1 (10,303 Records)",
        "",
        f"- **Dataset:** `{cfg['dataset_relative_path']}`",
        f"- **Shape:** `{df.shape[0]}` rows × `{df.shape[1]}` columns (`13` input features + `target`)",
        f"- **Target Distribution:** `0` (No Heart Disease) = `{target_counts['0']}` ({target_pct['0']}%), `1` (Heart Disease) = `{target_counts['1']}` ({target_pct['1']}%)",
        f"- **Duplicate Rows:** `{report['duplicate_rows']}`",
        f"- **Missing Values:** `ca` = `{missing_counts['ca']}` ({missing_pct['ca']}%), `thal` = `{missing_counts['thal']}` ({missing_pct['thal']}%)",
        f"- **Provenance Check:** `{non_null_matches}` of 297 non-null original Cleveland records appear verbatim in this dataset (nested/overlapping expansion).",
        "",
        "## Descriptive Statistics (Numerical Features)",
        "",
        "| Feature | Mean | Median | Std | Min | Max | IQR Outliers |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for col in num_cols:
        st = desc_stats[col]
        md_lines.append(
            f"| {col} | {st['mean']} | {st['median']} | {st['std']} | {st['min']} | {st['max']} | {outliers_iqr[col]} |"
        )
    with open(REPORTS_DIR / "EDA_REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"Step 1 EDA complete. Rows={total_rows}, Missing={{ca:{missing_counts['ca']}, thal:{missing_counts['thal']}}}")
    return report


if __name__ == "__main__":
    run_eda()
