"""
Step 1: Exploratory Data Analysis (EDA) for CKD Combined V2 (45,400 records).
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
    load_config,
    load_v2_dataset,
    safe_path,
    save_json,
)


def run_eda() -> dict:
    ensure_dirs()
    cfg = load_config()
    raw_df = load_v2_dataset()
    df = clean_string_columns(raw_df, cfg)

    orig_clean = clean_string_columns(pd.read_csv(safe_path(PROJECT_ROOT / cfg["original_dataset_relative_path"])), cfg)
    v1_clean = clean_string_columns(pd.read_csv(safe_path(PROJECT_ROOT / cfg["v1_dataset_relative_path"])), cfg)

    num_cols = cfg["numerical_features"]
    cat_cols = cfg["categorical_features"]
    target_col = cfg["target_column"]
    feat_cols = cfg["feature_order"]

    orig_keys = set(orig_clean.fillna("__NA__").astype(str).agg("|".join, axis=1))
    v1_keys = set(v1_clean.fillna("__NA__").astype(str).agg("|".join, axis=1))
    v2_keys = set(df.fillna("__NA__").astype(str).agg("|".join, axis=1))

    orig_overlap = len(orig_keys.intersection(v2_keys))
    v1_overlap = len(v1_keys.intersection(v2_keys))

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
        outliers_iqr[col] = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        desc_stats[col] = {
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "std": round(float(s.std()), 4),
            "min": round(float(s.min()), 4),
            "max": round(float(s.max()), 4),
        }

    cat_distributions = {
        col: {("NaN" if pd.isna(k) else str(k)): int(v) for k, v in df[col].value_counts(dropna=False).items()}
        for col in cat_cols
    }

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
        "overlap_with_original_400": orig_overlap,
        "overlap_with_v1_10400": v1_overlap,
        "descriptive_statistics": desc_stats,
        "iqr_outlier_counts": outliers_iqr,
        "categorical_distributions": cat_distributions,
        "pearson_correlation_with_target": corr_with_target,
    }
    save_json(REPORTS_DIR / "eda_report.json", report)

    # 1. Target Distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["Not CKD (0)", "CKD (1)"]
    counts = [target_counts.get("notckd", 0), target_counts.get("ckd", 0)]
    bars = ax.bar(labels, counts, color=["#0d9488", "#dc2626"], width=0.5)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, c + 400, f"{c} ({c/total_rows*100:.1f}%)", ha="center", fontweight="bold")
    ax.set_title("CKD Combined V2 (n=45,400) — Target Distribution")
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
    ax.set_title("Missingness by Feature — CKD Combined V2 (n=45,400)")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_missingness.png"), dpi=150)
    plt.close()

    # 3. Correlation Heatmap
    corr_df = df[num_cols].copy()
    corr_df["target"] = y_num
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Numerical Feature Correlation Heatmap — CKD Combined V2")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "eda_corr.png"), dpi=150)
    plt.close()

    md = [
        "# EDA Report — CKD Combined V2 (45,400 Records)",
        "",
        f"- **Dataset:** `{cfg['dataset_relative_path']}`",
        f"- **Shape:** `{df.shape[0]}` rows × `{df.shape[1]}` columns (`24` predictors + `classification`)",
        f"- **Target:** `ckd` = `{target_counts['ckd']}` ({target_pct['ckd']}%), `notckd` = `{target_counts['notckd']}` ({target_pct['notckd']}%)",
        f"- **Duplicates:** Exact = `{report['exact_duplicate_rows']}`, Feature-only = `{report['feature_only_duplicates']}`",
        f"- **Overlap:** `{v1_overlap}` / `10,400` V1 rows and `{orig_overlap}` / `400` original UCI CKD rows appear verbatim in V2.",
    ]
    with open(safe_path(REPORTS_DIR / "EDA_REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print(f"Step 1 EDA complete. Rows={total_rows}, V1 overlap={v1_overlap}/10400, Orig overlap={orig_overlap}/400")
    return report


if __name__ == "__main__":
    run_eda()
