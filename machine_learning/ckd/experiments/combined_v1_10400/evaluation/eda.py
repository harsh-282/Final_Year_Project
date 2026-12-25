"""
Step 1: Exploratory Data Analysis (EDA) for CKD Combined V1 (10,400 records).
Generates eda_report.json, EDA_REPORT.md, and visualizations in evaluation/plots/.
Does NOT modify the source CSV.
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
    clean_string_columns,
    ensure_dirs,
    load_combined_dataset,
    load_config,
    safe_path,
    save_json,
)


def run_eda() -> dict:
    ensure_dirs()
    cfg = load_config()
    raw_df = load_combined_dataset()
    df = clean_string_columns(raw_df, cfg)

    orig_raw = pd.read_csv(safe_path(PROJECT_ROOT / cfg["original_dataset_relative_path"]))
    orig_clean = clean_string_columns(orig_raw, cfg)

    num_cols = cfg["numerical_features"]
    cat_cols = cfg["categorical_features"]
    target_col = cfg["target_column"]
    feat_cols = cfg["feature_order"]

    # Check overlap against original 400-row dataset (by exact non-null rows & complete rows)
    orig_complete = orig_clean.dropna()
    comb_complete = df.dropna()
    complete_matches = int(len(pd.merge(orig_complete, comb_complete, how="inner")))

    # Also check string-key overlap on all 25 columns (filling NaN with sentinel)
    orig_keys = set(orig_clean.fillna("__NA__").astype(str).agg("|".join, axis=1))
    comb_keys = set(df.fillna("__NA__").astype(str).agg("|".join, axis=1))
    exact_row_overlap = len(orig_keys.intersection(comb_keys))

    total_rows = len(df)
    target_counts = {str(k): int(v) for k, v in df[target_col].value_counts().sort_index().items()}
    target_pct = {k: round(v / total_rows * 100.0, 2) for k, v in target_counts.items()}

    missing_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    missing_pct = {col: round(cnt / total_rows * 100.0, 2) for col, cnt in missing_counts.items()}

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
        vc = df[col].value_counts(dropna=False)
        cat_distributions[col] = {("NaN" if pd.isna(k) else str(k)): int(v) for k, v in vc.items()}

    y_num = df[target_col].map(cfg["target_mapping"])
    corr_with_target = {col: round(float(df[col].corr(y_num)), 4) for col in num_cols}

    report = {
        "experiment": cfg["experiment_name"],
        "dataset_path": cfg["dataset_relative_path"],
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": list(df.columns),
        "first_5_records": raw_df.head(5).fillna("NaN").to_dict(orient="records"),
        "last_5_records": raw_df.tail(5).fillna("NaN").to_dict(orient="records"),
        "dtypes": {col: str(dt) for col, dt in raw_df.dtypes.items()},
        "target_distribution": target_counts,
        "target_percentages": target_pct,
        "missing_counts": missing_counts,
        "missing_percentages": missing_pct,
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "feature_only_duplicates": int(df.duplicated(subset=feat_cols).sum()),
        "exact_row_overlap_with_original_400": int(exact_row_overlap),
        "complete_row_overlap_with_original_400": complete_matches,
        "descriptive_statistics": desc_stats,
        "iqr_outlier_counts": outliers_iqr,
        "categorical_distributions": cat_distributions,
        "pearson_correlation_with_target": corr_with_target,
    }
    save_json(REPORTS_DIR / "eda_report.json", report)

    # 1. Target Distribution Plot
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["Not CKD (0)", "CKD (1)"]
    counts = [target_counts.get("notckd", 0), target_counts.get("ckd", 0)]
    bars = ax.bar(labels, counts, color=["#0d9488", "#dc2626"], width=0.5)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, c + 120, f"{c} ({c/total_rows*100:.1f}%)", ha="center", fontweight="bold")
    ax.set_title("CKD Combined V1 (n=10,400) — Target Distribution")
    ax.set_ylabel("Record Count")
    ax.set_ylim(0, max(counts) * 1.15)
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_target.png"), dpi=150)
    plt.close()

    # 2. Missingness Bar Chart
    miss_items = sorted([(k, v) for k, v in missing_pct.items() if v > 0], key=lambda x: x[1], reverse=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh([x[0] for x in miss_items][::-1], [x[1] for x in miss_items][::-1], color="#2563eb")
    ax.set_xlabel("Missing Percentage (%)")
    ax.set_title("Missingness by Feature — CKD Combined V1 (n=10,400)")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_missingness.png"), dpi=150)
    plt.close()

    # 3. Numerical Histograms (top 6 key labs)
    key_labs = ["hemo", "pcv", "sc", "bu", "bgr", "age"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, col in zip(axes.flatten(), key_labs):
        ax.hist(df[col].dropna(), bins=25, color="#0d9488", edgecolor="white", alpha=0.85)
        ax.set_title(f"{col} Distribution")
    plt.suptitle("Key Numerical Lab Histograms — CKD Combined V1", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_histograms.png"), dpi=150)
    plt.close()

    # 4. Correlation Heatmap (numerical features + target)
    corr_df = df[num_cols].copy()
    corr_df["target"] = y_num
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Numerical Feature Correlation Heatmap — CKD Combined V1")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_corr.png"), dpi=150)
    plt.close()

    md = [
        "# EDA Report — CKD Combined V1 (10,400 Records)",
        "",
        f"- **Dataset:** `{cfg['dataset_relative_path']}`",
        f"- **Shape:** `{df.shape[0]}` rows × `{df.shape[1]}` columns (`24` predictors + `classification`, `id` already excluded)",
        f"- **Target Distribution:** `ckd` = `{target_counts.get('ckd', 0)}` ({target_pct.get('ckd', 0)}%), `notckd` = `{target_counts.get('notckd', 0)}` ({target_pct.get('notckd', 0)}%)",
        f"- **Duplicates:** Exact = `{report['exact_duplicate_rows']}`, Feature-only = `{report['feature_only_duplicates']}`",
        f"- **Provenance Check:** `{exact_row_overlap}` of 400 original UCI CKD rows match verbatim inside `10,400` (`{complete_matches}` complete-row matches).",
        "",
        "## Top Missing-Value Columns",
        "",
        "| Feature | Missing Count | Missing % |",
        "|---|---:|---:|",
    ]
    for col, pct in miss_items[:10]:
        md.append(f"| {col} | {missing_counts[col]} | {pct}% |")
    with open(safe_path(REPORTS_DIR / "EDA_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"Step 1 EDA complete. Rows={total_rows}, Overlap with original 400={exact_row_overlap}")
    return report


if __name__ == "__main__":
    run_eda()
