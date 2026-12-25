"""
Step 1: Exploratory Data Analysis (EDA) for Heart Disease Combined V2 (45,303 records).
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
    orig_df = pd.read_csv(safe_path(PROJECT_ROOT / cfg["original_dataset_relative_path"]))
    v1_df = pd.read_csv(safe_path(PROJECT_ROOT / cfg["v1_dataset_relative_path"]))

    num_cols = cfg["numerical_features"]
    cat_cols = cfg["ordinal_binary_features"] + cfg["nominal_features"]
    target_col = cfg["target_column"]
    feat_cols = cfg["feature_order"]

    orig_non_null_matches = int(len(pd.merge(orig_df.dropna(), df.dropna(), how="inner")))
    v1_non_null_matches = int(len(pd.merge(v1_df.dropna(), df.dropna(), how="inner")))
    v1_exact_matches = int(len(pd.merge(v1_df.fillna(-999), df.fillna(-999), how="inner")))

    total_rows = len(df)
    target_counts = {str(k): int(v) for k, v in df[target_col].value_counts().sort_index().items()}
    target_pct = {k: round(v / total_rows * 100.0, 2) for k, v in target_counts.items()}

    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    missing_pct = {col: round(cnt / total_rows * 100.0, 4) for col, cnt in missing_counts.items()}

    desc_stats = {}
    outliers_iqr = {}
    for col in num_cols:
        s = df[col].dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        outliers_iqr[col] = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        desc_stats[col] = {
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }

    cat_distributions = {}
    for col in cat_cols:
        vc = df[col].value_counts(dropna=False).sort_index()
        cat_distributions[col] = {("NaN" if pd.isna(k) else str(int(k))): int(v) for k, v in vc.items()}

    corr_with_target = {col: round(float(df[col].corr(df[target_col])), 4) for col in feat_cols}

    report = {
        "experiment": cfg["experiment_name"],
        "dataset_path": cfg["dataset_relative_path"],
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": list(df.columns),
        "first_5_records": df.head(5).fillna("NaN").to_dict(orient="records"),
        "last_5_records": df.tail(5).fillna("NaN").to_dict(orient="records"),
        "dtypes": {col: str(dt) for col, dt in df.dtypes.items()},
        "target_distribution": target_counts,
        "target_percentages": target_pct,
        "missing_counts": missing_counts,
        "missing_percentages": missing_pct,
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "feature_only_duplicates": int(df.duplicated(subset=feat_cols).sum()),
        "non_null_overlap_with_cleveland_303": orig_non_null_matches,
        "exact_overlap_with_v1_10303": v1_exact_matches,
        "non_null_overlap_with_v1_10303": v1_non_null_matches,
        "descriptive_statistics": desc_stats,
        "iqr_outlier_counts": outliers_iqr,
        "categorical_distributions": cat_distributions,
        "pearson_correlation_with_target": corr_with_target,
    }
    save_json(REPORTS_DIR / "eda_report.json", report)

    # 1. Target Distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["No Heart Disease (0)", "Heart Disease (1)"]
    counts = [target_counts.get("0", 0), target_counts.get("1", 0)]
    bars = ax.bar(labels, counts, color=["#0d9488", "#dc2626"], width=0.5)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, c + 400, f"{c} ({c/total_rows*100:.1f}%)", ha="center", fontweight="bold")
    ax.set_title("Heart Disease Combined V2 (n=45,303) — Target Distribution")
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
        axes[idx].set_title(col)
    axes[-1].axis("off")
    plt.suptitle("Numerical Feature Histograms — Heart Disease Combined V2", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_histograms.png"), dpi=150)
    plt.close()

    # 3. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 8})
    ax.set_title("Feature Correlation Heatmap — Heart Disease Combined V2")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_corr.png"), dpi=150)
    plt.close()

    md = [
        "# EDA Report — Heart Disease Combined V2 (45,303 Records)",
        "",
        f"- **Dataset:** `{cfg['dataset_relative_path']}`",
        f"- **Shape:** `{df.shape[0]}` rows × `{df.shape[1]}` columns",
        f"- **Target:** `0` = `{target_counts['0']}` ({target_pct['0']}%), `1` = `{target_counts['1']}` ({target_pct['1']}%)",
        f"- **Missing:** `ca` = `{missing_counts['ca']}` ({missing_pct['ca']}%), `thal` = `{missing_counts['thal']}` ({missing_pct['thal']}%)",
        f"- **Duplicates:** Exact = `{report['exact_duplicate_rows']}`, Feature-only = `{report['feature_only_duplicates']}`",
        f"- **Overlap:** `{v1_exact_matches}` / `10,303` V1 rows and `{orig_non_null_matches}` / `297` non-null Cleveland rows appear verbatim in V2.",
    ]
    with open(safe_path(REPORTS_DIR / "EDA_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"Step 1 EDA complete. Rows={total_rows}, V1 overlap={v1_exact_matches}/10303, Orig non-null overlap={orig_non_null_matches}/297")
    return report


if __name__ == "__main__":
    run_eda()
