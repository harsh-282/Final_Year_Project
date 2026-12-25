"""
Step 1: Exploratory Data Analysis (EDA) for Diabetes Combined V2 (45,768 records).
Checks shape, dtypes, missingness, duplicates, target distribution, PIMA & V1 overlap,
and generates EDA plots + eda_report.json + EDA_REPORT.md.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    load_config,
    load_v2_dataset,
    safe_path,
    save_json,
)


def run_eda() -> dict:
    ensure_dirs()
    cfg = load_config()
    df = load_v2_dataset()
    feature_order = cfg["feature_order"]
    target_col = cfg["target_column"]
    all_cols = feature_order + [target_col]

    pima_df = pd.read_csv(
        safe_path(PROJECT_ROOT / cfg["original_dataset_relative_path"]),
        header=None,
        names=all_cols,
    )
    v1_df = pd.read_csv(safe_path(PROJECT_ROOT / cfg["v1_dataset_relative_path"]))

    # Overlap checks using exact row merge
    pima_matches = int(len(pd.merge(pima_df.drop_duplicates(), df, how="inner")))
    v1_matches = int(len(pd.merge(v1_df.drop_duplicates(), df, how="inner")))

    total_rows = len(df)
    target_counts = {str(k): int(v) for k, v in df[target_col].value_counts().sort_index().items()}
    target_pct = {k: round(v / total_rows * 100.0, 2) for k, v in target_counts.items()}

    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    missing_pct = {col: round(cnt / total_rows * 100.0, 4) for col, cnt in missing_counts.items()}

    desc_stats = {}
    outliers_iqr = {}
    for col in feature_order:
        s = df[col].dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers_iqr[col] = int(((s < lower) | (s > upper)).sum())
        desc_stats[col] = {
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }

    corr_with_target = {col: round(float(df[col].corr(df[target_col])), 4) for col in feature_order}

    report = {
        "experiment": cfg["experiment_name"],
        "dataset_path": cfg["dataset_relative_path"],
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": list(df.columns),
        "first_5_records": df.head(5).to_dict(orient="records"),
        "last_5_records": df.tail(5).to_dict(orient="records"),
        "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
        "target_distribution": target_counts,
        "target_percentages": target_pct,
        "missing_counts": missing_counts,
        "missing_percentages": missing_pct,
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "feature_only_duplicates": int(df.duplicated(subset=feature_order).sum()),
        "overlap_with_pima_768": pima_matches,
        "overlap_with_v1_10768": v1_matches,
        "descriptive_statistics": desc_stats,
        "iqr_outlier_counts": outliers_iqr,
        "pearson_correlation_with_target": corr_with_target,
    }
    save_json(REPORTS_DIR / "eda_report.json", report)

    # 1. Target Distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["No Diabetes (0)", "Diabetes (1)"]
    counts = [target_counts.get("0", 0), target_counts.get("1", 0)]
    bars = ax.bar(labels, counts, color=["#0d9488", "#dc2626"], width=0.5)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, c + 400, f"{c} ({c/total_rows*100:.1f}%)", ha="center", fontweight="bold")
    ax.set_title("Diabetes Combined V2 (n=45,768) — Outcome Distribution")
    ax.set_ylabel("Record Count")
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_target.png"), dpi=150)
    plt.close()

    # 2. Histograms
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    for ax, col in zip(axes.flatten(), feature_order):
        ax.hist(df[col], bins=25, color="#2563eb", edgecolor="white", alpha=0.85)
        ax.set_title(col)
    plt.suptitle("Feature Distributions — Diabetes Combined V2 (n=45,768)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_histograms.png"), dpi=150)
    plt.close()

    # 3. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Feature Correlation Heatmap — Diabetes Combined V2")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_corr.png"), dpi=150)
    plt.close()

    md = [
        "# EDA Report — Diabetes Combined V2 (45,768 Records)",
        "",
        f"- **Dataset:** `{cfg['dataset_relative_path']}`",
        f"- **Shape:** `{df.shape[0]}` rows × `{df.shape[1]}` columns",
        f"- **Outcome:** `0` = `{target_counts['0']}` ({target_pct['0']}%), `1` = `{target_counts['1']}` ({target_pct['1']}%)",
        f"- **Duplicates:** Exact = `{report['exact_duplicate_rows']}`, Feature-only = `{report['feature_only_duplicates']}`",
        f"- **Overlap:** `{pima_matches}` PIMA rows & `{v1_matches}` V1 rows appear verbatim in V2.",
    ]
    with open(safe_path(REPORTS_DIR / "EDA_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"Step 1 EDA complete. Rows={total_rows}, V1 overlap={v1_matches}/{len(v1_df)}")
    return report


if __name__ == "__main__":
    run_eda()
