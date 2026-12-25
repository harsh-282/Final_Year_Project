"""
Step 10A-C: SHAP & LIME Explainability + Standardized XAI JSON
for Heart Disease Combined V1 (10,303 records).
"""

import json
import sys
from pathlib import Path

import joblib
import lime.lime_tabular
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

EXP_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = EXP_DIR.parent.parent.parent.parent
for p in (str(EXP_DIR), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common_utils import (
    REPORTS_DIR,
    SAVED_MODELS_DIR,
    XAI_PLOTS_DIR,
    ensure_dirs,
    get_train_test_split,
    load_config,
    safe_path,
    save_json,
)
from machine_learning.shared.xai.explanation_schema import build_standardized_explanation_response


def _map_transformed_to_original(trans_name: str, feature_order: list[str]) -> str:
    """Map ColumnTransformer output name (e.g. 'nom__cp_4.0') back to original feature ('cp')."""
    clean = trans_name.split("__", 1)[-1]
    for orig in sorted(feature_order, key=len, reverse=True):
        if clean == orig or clean.startswith(f"{orig}_"):
            return orig
    return clean


def run_xai() -> dict:
    ensure_dirs()
    cfg = load_config()
    feature_order = cfg["feature_order"]
    X_train, X_test, y_train, y_test = get_train_test_split()

    model = joblib.load(safe_path(SAVED_MODELS_DIR / "heart_disease_final_model.joblib"))
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]

    with open(safe_path(REPORTS_DIR / "final_evaluation_report.json"), "r", encoding="utf-8") as f:
        final_rep = json.load(f)
    selected_name = final_rep["selected_final_model"]

    trans_names = list(prep.get_feature_names_out())
    clean_trans_names = [n.split("__", 1)[-1] for n in trans_names]

    X_train_t = prep.transform(X_train)
    X_test_t = prep.transform(X_test)

    # ------------------------------------------------------------------
    # 1. SHAP KernelExplainer (model-agnostic for Soft Voting ensemble)
    # ------------------------------------------------------------------
    background = shap.kmeans(X_train_t, 25)
    explainer = shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], background)

    n_shap_samples = 80
    X_explain_t = X_test_t[:n_shap_samples]
    shap_values = explainer.shap_values(X_explain_t, nsamples=100, silent=True)
    if isinstance(shap_values, list):
        shap_vals_pos = np.asarray(shap_values[1])
    else:
        shap_vals_pos = np.asarray(shap_values)

    mean_abs_trans = np.mean(np.abs(shap_vals_pos), axis=0)

    # Aggregate transformed importances back to original 13 features
    orig_agg = {f: 0.0 for f in feature_order}
    for t_name, imp in zip(trans_names, mean_abs_trans):
        orig_f = _map_transformed_to_original(t_name, feature_order)
        orig_agg[orig_f] = orig_agg.get(orig_f, 0.0) + float(imp)

    global_importance = sorted(
        [{"feature": k, "importance": round(v, 5)} for k, v in orig_agg.items()],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # SHAP Summary & Bar Plots
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals_pos, X_explain_t, feature_names=clean_trans_names, show=False, max_display=15)
    plt.title("SHAP Summary Plot — Heart Disease Combined V1 (Soft Voting Tuned)")
    plt.tight_layout()
    plt.savefig(safe_path(XAI_PLOTS_DIR / "shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5.5))
    shap.summary_plot(shap_vals_pos, X_explain_t, feature_names=clean_trans_names, plot_type="bar", show=False, max_display=15)
    plt.title("SHAP Global Feature Importance — Combined V1")
    plt.tight_layout()
    plt.savefig(safe_path(XAI_PLOTS_DIR / "shap_bar.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Local SHAP explanation for sample 0 (and sample 1)
    sample_idx = 0
    local_orig_contrib = {f: 0.0 for f in feature_order}
    for t_name, val in zip(trans_names, shap_vals_pos[sample_idx]):
        orig_f = _map_transformed_to_original(t_name, feature_order)
        local_orig_contrib[orig_f] += float(val)

    sample0_row = X_test.iloc[sample_idx]
    sample0_pred = int(model.predict(X_test.iloc[[sample_idx]])[0])
    sample0_prob = float(model.predict_proba(X_test.iloc[[sample_idx]])[0, 1])

    shap_local_features = sorted(
        [
            {"feature": f, "value": sample0_row[f], "contribution": local_orig_contrib[f]}
            for f in feature_order
        ],
        key=lambda x: abs(x["contribution"]),
        reverse=True,
    )

    # Local bar plot
    top_local = shap_local_features[:10][::-1]
    plt.figure(figsize=(8, 4.8))
    colors = ["#dc2626" if x["contribution"] >= 0 else "#0d9488" for x in top_local]
    plt.barh([x["feature"] for x in top_local], [x["contribution"] for x in top_local], color=colors)
    plt.axvline(0, color="black", lw=0.8)
    plt.title(f"Local SHAP (Sample 0 | Pred={sample0_pred}, P={sample0_prob:.3f})")
    plt.xlabel("SHAP Contribution (Original Feature Aggregated)")
    plt.tight_layout()
    plt.savefig(safe_path(XAI_PLOTS_DIR / "shap_local_sample0.png"), dpi=150)
    plt.close()

    shap_std_json = build_standardized_explanation_response(
        disease="heart_disease",
        model_name=selected_name,
        pred_class=sample0_pred,
        pred_label="Heart Disease" if sample0_pred == 1 else "No Heart Disease",
        probability=sample0_prob,
        method="SHAP",
        local_features=shap_local_features,
        global_importance=global_importance,
    )
    shap_std_json["explainer_type"] = "KernelExplainer (kmeans=25, n_explain=80)"
    shap_std_json["sample_actual_label"] = int(y_test.iloc[sample_idx])
    save_json(EXP_DIR / "explainability" / "shap_results.json", shap_std_json)

    # ------------------------------------------------------------------
    # 2. LIME TabularExplainer on raw 13-feature space
    # ------------------------------------------------------------------
    X_train_lime = X_train.copy()
    for col in ["ca", "thal"]:
        X_train_lime[col] = X_train_lime[col].fillna(X_train_lime[col].mode()[0])

    cat_indices = [
        feature_order.index(c)
        for c in cfg["ordinal_binary_features"] + cfg["nominal_features"]
    ]
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_lime.to_numpy(dtype=float),
        feature_names=feature_order,
        class_names=["No Heart Disease", "Heart Disease"],
        categorical_features=cat_indices,
        mode="classification",
        random_state=42,
    )

    def lime_predict_fn(arr: np.ndarray) -> np.ndarray:
        df_in = pd.DataFrame(arr, columns=feature_order)
        return model.predict_proba(df_in)

    sample0_arr = X_test.iloc[sample_idx].fillna(X_train_lime.median()).to_numpy(dtype=float)
    lime_exp = lime_explainer.explain_instance(
        data_row=sample0_arr,
        predict_fn=lime_predict_fn,
        num_features=13,
        num_samples=500,
    )

    # Map LIME rule weights back to original feature names
    local_map = lime_exp.local_exp[1]
    lime_local_features = []
    for feat_idx, weight in local_map:
        fname = feature_order[feat_idx]
        lime_local_features.append({
            "feature": fname,
            "value": sample0_row[fname],
            "contribution": float(weight),
        })

    fig = lime_exp.as_pyplot_figure(label=1)
    fig.set_size_inches(8, 5)
    plt.title(f"LIME Local Explanation (Sample 0 | Pred={sample0_pred}, P={sample0_prob:.3f})")
    plt.tight_layout()
    plt.savefig(safe_path(XAI_PLOTS_DIR / "lime_local_sample0.png"), dpi=150)
    plt.close()

    lime_std_json = build_standardized_explanation_response(
        disease="heart_disease",
        model_name=selected_name,
        pred_class=sample0_pred,
        pred_label="Heart Disease" if sample0_pred == 1 else "No Heart Disease",
        probability=sample0_prob,
        method="LIME",
        local_features=lime_local_features,
        global_importance=global_importance,
    )
    lime_std_json["explainer_type"] = "LimeTabularExplainer (num_samples=500)"
    lime_std_json["sample_actual_label"] = int(y_test.iloc[sample_idx])
    save_json(EXP_DIR / "explainability" / "lime_results.json", lime_std_json)

    print("Step 10 SHAP & LIME explainability completed successfully.")
    return {"shap": shap_std_json, "lime": lime_std_json}


if __name__ == "__main__":
    run_xai()
