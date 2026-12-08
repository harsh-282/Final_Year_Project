"""
Step 9: SHAP and LIME Explainability for the PIMA Indians Diabetes models.

Generates global and local explanations for two already-trained pipelines:
1. Random Forest (`saved_models/random_forest_pipeline.joblib`)
2. Soft Voting Ensemble (`saved_models/diabetes_soft_voting_ensemble.joblib`)

Important:
- Does not modify the original CSV or retrain/modify saved models.
- Model explanations describe how features influenced the model's predicted
  probability; they are NOT medical or causal proof.
"""

import json
from pathlib import Path
import sys
import joblib
import matplotlib

# Use non-interactive backend so SHAP plots save cleanly to PNG files
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ensure `machine_learning/diabetes/` is on sys.path
DIABETES_DIR = Path(__file__).resolve().parents[1]
if str(DIABETES_DIR) not in sys.path:
    sys.path.insert(0, str(DIABETES_DIR))

from preprocessing.preprocess import load_and_split_data  # noqa: E402

try:
    import shap
except ImportError as exc:
    raise ImportError(
        "SHAP is not installed. Install it with: pip install shap"
    ) from exc

try:
    from lime.lime_tabular import LimeTabularExplainer
except ImportError as exc:
    raise ImportError(
        "LIME is not installed. Install it with: pip install lime"
    ) from exc

CLASS_NAMES = ["No Diabetes (0)", "Diabetes (1)"]


def load_saved_pipeline(model_path: Path):
    """Load an already-trained Joblib pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found: {model_path}\n"
            "Run training/train.py and training/ensemble.py first."
        )
    return joblib.load(model_path)


def extract_positive_class_shap(shap_exp, feature_names: list[str], data_df: pd.DataFrame):
    """
    Normalize SHAP Explanation outputs across SHAP versions into a 2D
    Explanation object for the positive class (Outcome = 1).
    """
    values = np.asarray(shap_exp.values)
    base_values = np.asarray(shap_exp.base_values)

    if values.ndim == 3:
        # Shape: (n_samples, n_features, n_classes) -> select class 1
        values = values[:, :, 1]
    if base_values.ndim == 2:
        base_values = base_values[:, 1]
    elif base_values.ndim == 1 and base_values.shape[0] == 2 and len(data_df) != 2:
        base_values = np.full(len(data_df), float(base_values[1]))

    return shap.Explanation(
        values=values,
        base_values=base_values,
        data=data_df.values,
        feature_names=feature_names,
    )


def save_shap_plots(
    shap_exp,
    summary_path: Path,
    bar_path: Path,
    local_path: Path,
    sample_idx: int,
    model_label: str,
) -> None:
    """Save SHAP beeswarm summary, global bar, and local waterfall plots."""
    plt.figure(figsize=(8.5, 5.5))
    shap.plots.beeswarm(shap_exp, max_display=len(shap_exp.feature_names), show=False)
    plt.title(f"{model_label} — SHAP Summary (Outcome = 1)")
    plt.tight_layout()
    plt.savefig(summary_path, dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8.0, 5.0))
    shap.plots.bar(shap_exp, max_display=len(shap_exp.feature_names), show=False)
    plt.title(f"{model_label} — Global Mean |SHAP| Importance")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8.5, 5.5))
    shap.plots.waterfall(shap_exp[sample_idx], max_display=len(shap_exp.feature_names), show=False)
    plt.title(f"{model_label} — Local SHAP Explanation (Test Sample #{sample_idx})")
    plt.tight_layout()
    plt.savefig(local_path, dpi=150, bbox_inches="tight")
    plt.close()


def summarize_shap_global(shap_exp, feature_names: list[str]) -> list[dict]:
    """Return features sorted by mean absolute SHAP value (global importance)."""
    mean_abs = np.mean(np.abs(shap_exp.values), axis=0)
    ranked = sorted(
        zip(feature_names, mean_abs),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    return [
        {"feature": feat, "mean_abs_shap": round(float(val), 5)}
        for feat, val in ranked
    ]


def summarize_shap_local(
    shap_exp, sample_idx: int, raw_row: pd.Series, feature_names: list[str]
) -> dict:
    """Extract positive and negative local SHAP contributions for one sample."""
    sample_vals = shap_exp.values[sample_idx]
    contributions = []
    for feat, val in zip(feature_names, sample_vals):
        raw_val = raw_row[feat]
        contributions.append(
            {
                "feature": feat,
                "raw_value": None if pd.isna(raw_val) else round(float(raw_val), 4),
                "shap_value": round(float(val), 5),
                "direction": "increases_diabetes_risk" if val >= 0 else "decreases_diabetes_risk",
            }
        )
    contributions.sort(key=lambda x: abs(x["shap_value"]), reverse=True)

    base_val = float(
        shap_exp.base_values[sample_idx]
        if np.ndim(shap_exp.base_values) > 0
        else shap_exp.base_values
    )
    return {
        "base_value": round(base_val, 5),
        "shap_sum_plus_base": round(base_val + float(np.sum(sample_vals)), 5),
        "positive_contributions": [c for c in contributions if c["shap_value"] > 0],
        "negative_contributions": [c for c in contributions if c["shap_value"] < 0],
        "all_contributions_ranked": contributions,
    }


def run_explainability() -> None:
    """Run SHAP and LIME explanations for Random Forest and Soft Voting Ensemble."""
    dataset_path = DIABETES_DIR / "dataset" / "pima-indians-diabetes.csv"
    rf_path = DIABETES_DIR / "saved_models" / "random_forest_pipeline.joblib"
    ens_path = DIABETES_DIR / "saved_models" / "diabetes_soft_voting_ensemble.joblib"
    out_dir = DIABETES_DIR / "explainability"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Record file metadata to verify read-only integrity
    csv_stat = (dataset_path.stat().st_size, dataset_path.stat().st_mtime)
    rf_stat = (rf_path.stat().st_size, rf_path.stat().st_mtime)
    ens_stat = (ens_path.stat().st_size, ens_path.stat().st_mtime)

    # 1-4. Reproduce exact stratified 80/20 split and load saved pipelines
    X_train, X_test, y_train, y_test = load_and_split_data(dataset_path)
    feature_names = list(X_train.columns)

    rf_pipeline = load_saved_pipeline(rf_path)
    ens_pipeline = load_saved_pipeline(ens_path)

    # Apply the exact saved preprocessor (imputer + scaler) without refitting
    preprocessor = rf_pipeline.named_steps["preprocessor"]
    X_train_proc = pd.DataFrame(
        preprocessor.transform(X_train), columns=feature_names, index=X_train.index
    )
    X_test_proc = pd.DataFrame(
        preprocessor.transform(X_test), columns=feature_names, index=X_test.index
    )

    # Select a clear positive test sample (true Outcome=1 with highest ensemble probability)
    ens_probs = ens_pipeline.predict_proba(X_test)[:, 1]
    rf_probs = rf_pipeline.predict_proba(X_test)[:, 1]
    pos_indices = np.where(y_test.values == 1)[0]
    sample_idx = int(pos_indices[np.argmax(ens_probs[pos_indices])])

    print("=" * 84)
    print("PIMA INDIANS DIABETES - STEP 9: SHAP & LIME EXPLAINABILITY")
    print("=" * 84)
    print(f"SHAP version: {shap.__version__}")
    print(
        f"Explaining Test Sample #{sample_idx} (Actual Outcome = {int(y_test.iloc[sample_idx])}):"
    )
    print(f"  Random Forest P(Diabetes=1)        : {rf_probs[sample_idx]:.4f}")
    print(f"  Soft Voting Ensemble P(Diabetes=1) : {ens_probs[sample_idx]:.4f}\n")

    # ------------------------------------------------------------------
    # PART A: SHAP - Random Forest (TreeExplainer)
    # ------------------------------------------------------------------
    rf_clf = rf_pipeline.named_steps["classifier"]
    rf_explainer = shap.TreeExplainer(rf_clf)
    rf_shap_raw = rf_explainer(X_test_proc)
    rf_shap_exp = extract_positive_class_shap(rf_shap_raw, feature_names, X_test_proc)

    save_shap_plots(
        rf_shap_exp,
        out_dir / "random_forest_shap_summary.png",
        out_dir / "random_forest_shap_bar.png",
        out_dir / "random_forest_shap_local.png",
        sample_idx,
        "Random Forest",
    )

    # ------------------------------------------------------------------
    # PART B: SHAP - Soft Voting Ensemble (Model-Agnostic KernelExplainer)
    # ------------------------------------------------------------------
    # Summarize training background with 50 samples to keep CPU runtime fast
    background = shap.sample(X_train_proc, 50, random_state=42)
    ens_clf = ens_pipeline.named_steps["classifier"]

    def ens_pos_proba_scaled(scaled_array: np.ndarray) -> np.ndarray:
        return ens_clf.predict_proba(scaled_array)[:, 1]

    ens_explainer = shap.KernelExplainer(ens_pos_proba_scaled, background)
    ens_shap_vals = ens_explainer.shap_values(X_test_proc, nsamples=100, silent=True)
    if isinstance(ens_shap_vals, list):
        ens_shap_vals = ens_shap_vals[1]
    ens_shap_vals = np.asarray(ens_shap_vals)
    if ens_shap_vals.ndim == 3:
        ens_shap_vals = ens_shap_vals[:, :, 1]

    ens_base = float(
        ens_explainer.expected_value[1]
        if np.ndim(ens_explainer.expected_value) > 0
        else ens_explainer.expected_value
    )
    ens_shap_exp = shap.Explanation(
        values=ens_shap_vals,
        base_values=np.full(len(X_test_proc), ens_base),
        data=X_test_proc.values,
        feature_names=feature_names,
    )

    save_shap_plots(
        ens_shap_exp,
        out_dir / "ensemble_shap_summary.png",
        out_dir / "ensemble_shap_bar.png",
        out_dir / "ensemble_shap_local.png",
        sample_idx,
        "Soft Voting Ensemble",
    )

    # ------------------------------------------------------------------
    # PART C: LIME - Local Explanations on Raw Feature Scale
    # ------------------------------------------------------------------
    # Extract the training-fitted imputer only (no scaler) so LIME operates
    # on raw clinical units without NaN errors and calls the full pipeline.
    fitted_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    X_train_imputed_raw = fitted_imputer.transform(X_train)
    X_test_imputed_raw = fitted_imputer.transform(X_test)

    lime_explainer = LimeTabularExplainer(
        training_data=X_train_imputed_raw,
        feature_names=feature_names,
        class_names=CLASS_NAMES,
        mode="classification",
        random_state=42,
    )

    def make_raw_predict_fn(pipeline):
        def predict_raw(raw_array: np.ndarray) -> np.ndarray:
            raw_df = pd.DataFrame(raw_array, columns=feature_names)
            return pipeline.predict_proba(raw_df)
        return predict_raw

    sample_raw_imputed = X_test_imputed_raw[sample_idx]

    rf_lime_exp = lime_explainer.explain_instance(
        data_row=sample_raw_imputed,
        predict_fn=make_raw_predict_fn(rf_pipeline),
        num_features=len(feature_names),
    )
    rf_lime_exp.save_to_file(str(out_dir / "random_forest_lime_explanation.html"))

    ens_lime_exp = lime_explainer.explain_instance(
        data_row=sample_raw_imputed,
        predict_fn=make_raw_predict_fn(ens_pipeline),
        num_features=len(feature_names),
    )
    ens_lime_exp.save_to_file(str(out_dir / "ensemble_lime_explanation.html"))

    # Collect structured results for console & JSON output
    rf_global = summarize_shap_global(rf_shap_exp, feature_names)
    ens_global = summarize_shap_global(ens_shap_exp, feature_names)
    rf_local_shap = summarize_shap_local(
        rf_shap_exp, sample_idx, X_test.iloc[sample_idx], feature_names
    )
    ens_local_shap = summarize_shap_local(
        ens_shap_exp, sample_idx, X_test.iloc[sample_idx], feature_names
    )

    rf_lime_list = [
        {"rule": rule, "weight": round(float(w), 5)}
        for rule, w in rf_lime_exp.as_list(label=1)
    ]
    ens_lime_list = [
        {"rule": rule, "weight": round(float(w), 5)}
        for rule, w in ens_lime_exp.as_list(label=1)
    ]

    print("--- Global Feature Importance (Mean |SHAP| on Test Set) ---")
    print("Random Forest:")
    for item in rf_global:
        print(f"  {item['feature']:<26}: {item['mean_abs_shap']:.5f}")
    print("\nSoft Voting Ensemble:")
    for item in ens_global:
        print(f"  {item['feature']:<26}: {item['mean_abs_shap']:.5f}")

    print("\n--- Local LIME Top Contributions (Label = Diabetes (1)) ---")
    print("Random Forest LIME:")
    for item in rf_lime_list:
        print(f"  {item['rule']:<42} -> {item['weight']:+.5f}")
    print("\nSoft Voting Ensemble LIME:")
    for item in ens_lime_list:
        print(f"  {item['rule']:<42} -> {item['weight']:+.5f}")

    results_payload = {
        "note": (
            "SHAP and LIME values explain how input features contributed to each "
            "model's predicted probability; they do not establish medical causality."
        ),
        "explained_test_sample": {
            "test_index": sample_idx,
            "actual_outcome": int(y_test.iloc[sample_idx]),
            "raw_features": {
                k: None if pd.isna(v) else round(float(v), 4)
                for k, v in X_test.iloc[sample_idx].items()
            },
            "random_forest_prob_diabetes": round(float(rf_probs[sample_idx]), 4),
            "soft_voting_prob_diabetes": round(float(ens_probs[sample_idx]), 4),
        },
        "random_forest": {
            "shap_explainer": "TreeExplainer",
            "global_shap_importance": rf_global,
            "local_shap": rf_local_shap,
            "local_lime": rf_lime_list,
        },
        "soft_voting_ensemble": {
            "shap_explainer": "KernelExplainer (50-sample background, nsamples=100)",
            "global_shap_importance": ens_global,
            "local_shap": ens_local_shap,
            "local_lime": ens_lime_list,
        },
    }

    results_json_path = out_dir / "explainability_results.json"
    with open(results_json_path, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)

    csv_unchanged = (dataset_path.stat().st_size, dataset_path.stat().st_mtime) == csv_stat
    models_unchanged = (
        (rf_path.stat().st_size, rf_path.stat().st_mtime) == rf_stat
        and (ens_path.stat().st_size, ens_path.stat().st_mtime) == ens_stat
    )

    print("\n" + "-" * 84)
    print(f"Saved JSON & 8 visualization files in: {out_dir}")
    print(f"Original CSV unchanged : {csv_unchanged}")
    print(f"Saved models unchanged : {models_unchanged}")
    print("=" * 84)


if __name__ == "__main__":
    try:
        run_explainability()
    except (FileNotFoundError, ImportError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print(f"[ERROR] Explainability generation failed: {error}", file=sys.stderr)
        sys.exit(1)
