"""
Step 10A-B: SHAP (TreeExplainer for Random Forest / KernelExplainer fallback) &
LIME (LimeTabularExplainer) + Standardized XAI JSON for CKD Combined V1 (10,400 records).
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
    XAI_DIR,
    XAI_PLOTS_DIR,
    ensure_dirs,
    get_train_test_split,
    load_config,
    safe_path,
    save_json,
)
from machine_learning.shared.xai.explanation_schema import build_standardized_explanation_response


def _map_transformed_to_original(trans_name: str, feature_order: list[str]) -> str:
    clean = trans_name.split("__", 1)[-1]
    for orig in sorted(feature_order, key=len, reverse=True):
        if clean == orig or clean.startswith(f"{orig}_"):
            return orig
    return clean


def run_xai() -> dict:
    ensure_dirs()
    cfg = load_config()
    feature_order = cfg["feature_order"]
    cat_cols = cfg["categorical_features"]
    X_train, X_test, y_train, y_test = get_train_test_split()

    model = joblib.load(safe_path(SAVED_MODELS_DIR / "ckd_final_model.joblib"))
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]

    with open(safe_path(REPORTS_DIR / "final_evaluation_report.json"), "r", encoding="utf-8") as f:
        final_rep = json.load(f)
    selected_name = final_rep["selected_final_model"]

    trans_names = list(prep.get_feature_names_out())
    clean_trans_names = [n.split("__", 1)[-1] for n in trans_names]
    X_train_t = prep.transform(X_train)
    X_test_t = prep.transform(X_test)

    n_shap = 150
    X_explain_t = X_test_t[:n_shap]

    if "Random Forest" in selected_name or "XGBoost" in selected_name or "Decision Tree" in selected_name:
        explainer_name = "TreeExplainer"
        explainer = shap.TreeExplainer(clf)
        raw_shap = explainer.shap_values(X_explain_t)
        if isinstance(raw_shap, list):
            shap_vals_pos = np.asarray(raw_shap[1])
        else:
            arr = np.asarray(raw_shap)
            shap_vals_pos = arr[:, :, 1] if arr.ndim == 3 else arr
    else:
        explainer_name = "KernelExplainer (kmeans=25)"
        bg = shap.kmeans(X_train_t, 25)
        explainer = shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], bg)
        raw_shap = explainer.shap_values(X_explain_t[:80], nsamples=100, silent=True)
        shap_vals_pos = np.asarray(raw_shap[1] if isinstance(raw_shap, list) else raw_shap)
        X_explain_t = X_explain_t[:80]

    mean_abs_trans = np.mean(np.abs(shap_vals_pos), axis=0)
    orig_agg = {f: 0.0 for f in feature_order}
    for t_name, imp in zip(trans_names, mean_abs_trans):
        orig_agg[_map_transformed_to_original(t_name, feature_order)] += float(imp)

    global_importance = sorted(
        [{"feature": k, "importance": round(v, 5)} for k, v in orig_agg.items()],
        key=lambda x: x["importance"],
        reverse=True,
    )

    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_vals_pos, X_explain_t, feature_names=clean_trans_names, show=False, max_display=15)
    plt.title(f"SHAP Summary Plot — CKD Combined V1 ({selected_name})")
    plt.tight_layout()
    plt.savefig(safe_path(XAI_PLOTS_DIR / "shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5.5))
    shap.summary_plot(shap_vals_pos, X_explain_t, feature_names=clean_trans_names, plot_type="bar", show=False, max_display=15)
    plt.title(f"SHAP Global Importance — CKD Combined V1 ({selected_name})")
    plt.tight_layout()
    plt.savefig(safe_path(XAI_PLOTS_DIR / "shap_bar.png"), dpi=150, bbox_inches="tight")
    plt.close()

    sample_idx = 0
    local_orig = {f: 0.0 for f in feature_order}
    for t_name, val in zip(trans_names, shap_vals_pos[sample_idx]):
        local_orig[_map_transformed_to_original(t_name, feature_order)] += float(val)

    sample0_row = X_test.iloc[sample_idx]
    sample0_pred = int(model.predict(X_test.iloc[[sample_idx]])[0])
    sample0_prob = float(model.predict_proba(X_test.iloc[[sample_idx]])[0, 1])

    shap_local_features = sorted(
        [{"feature": f, "value": sample0_row[f], "contribution": local_orig[f]} for f in feature_order],
        key=lambda x: abs(x["contribution"]),
        reverse=True,
    )

    top_local = shap_local_features[:10][::-1]
    plt.figure(figsize=(8, 4.8))
    colors = ["#dc2626" if x["contribution"] >= 0 else "#0d9488" for x in top_local]
    plt.barh([x["feature"] for x in top_local], [x["contribution"] for x in top_local], color=colors)
    plt.axvline(0, color="black", lw=0.8)
    plt.title(f"Local SHAP (Sample 0 | Pred={sample0_pred}, P={sample0_prob:.3f})")
    plt.xlabel("SHAP Contribution (Aggregated to Original Feature)")
    plt.tight_layout()
    plt.savefig(safe_path(XAI_PLOTS_DIR / "shap_local_sample0.png"), dpi=150)
    plt.close()

    shap_std_json = build_standardized_explanation_response(
        disease="ckd",
        model_name=selected_name,
        pred_class=sample0_pred,
        pred_label="CKD" if sample0_pred == 1 else "Not CKD",
        probability=sample0_prob,
        method="SHAP",
        local_features=shap_local_features,
        global_importance=global_importance,
    )
    shap_std_json["explainer_type"] = explainer_name
    shap_std_json["sample_actual_label"] = int(y_test.iloc[sample_idx])
    save_json(XAI_DIR / "shap_results.json", shap_std_json)

    # ------------------------------------------------------------------
    # LIME TabularExplainer with categorical integer mapping
    # ------------------------------------------------------------------
    X_train_lime = X_train.copy()
    cat_mappings = {}
    cat_names_map = {}
    for col in cfg["numerical_features"]:
        med = float(X_train_lime[col].median())
        X_train_lime[col] = X_train_lime[col].fillna(med)
    for col in cat_cols:
        mode_val = str(X_train_lime[col].mode()[0])
        X_train_lime[col] = X_train_lime[col].fillna(mode_val).astype(str)
        cats = sorted(cfg["allowed_categorical_values"][col])
        cat_mappings[col] = {c: i for i, c in enumerate(cats)}
        cat_names_map[feature_order.index(col)] = cats
        X_train_lime[col] = X_train_lime[col].map(cat_mappings[col]).astype(float)

    cat_indices = [feature_order.index(c) for c in cat_cols]
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_lime.to_numpy(dtype=float),
        feature_names=feature_order,
        class_names=["Not CKD", "CKD"],
        categorical_features=cat_indices,
        categorical_names=cat_names_map,
        mode="classification",
        random_state=42,
    )

    def lime_predict_fn(arr: np.ndarray) -> np.ndarray:
        df_in = pd.DataFrame(arr, columns=feature_order)
        for col in cat_cols:
            inv = {i: c for c, i in cat_mappings[col].items()}
            df_in[col] = df_in[col].round().astype(int).map(inv).astype(object)
        return model.predict_proba(df_in)

    s0_num = X_test.iloc[sample_idx].copy()
    for col in cfg["numerical_features"]:
        if pd.isna(s0_num[col]):
            s0_num[col] = float(X_train[col].median())
    for col in cat_cols:
        val_s = str(X_train[col].mode()[0]) if pd.isna(s0_num[col]) else str(s0_num[col])
        s0_num[col] = float(cat_mappings[col][val_s])

    lime_exp = lime_explainer.explain_instance(
        data_row=s0_num.to_numpy(dtype=float),
        predict_fn=lime_predict_fn,
        num_features=12,
        num_samples=500,
    )

    lime_local_features = [
        {"feature": feature_order[idx], "value": sample0_row[feature_order[idx]], "contribution": float(w)}
        for idx, w in lime_exp.local_exp[1]
    ]

    fig = lime_exp.as_pyplot_figure(label=1)
    fig.set_size_inches(8, 5)
    plt.title(f"LIME Local Explanation (Sample 0 | Pred={sample0_pred}, P={sample0_prob:.3f})")
    plt.tight_layout()
    plt.savefig(safe_path(XAI_PLOTS_DIR / "lime_local_sample0.png"), dpi=150)
    plt.close()

    lime_std_json = build_standardized_explanation_response(
        disease="ckd",
        model_name=selected_name,
        pred_class=sample0_pred,
        pred_label="CKD" if sample0_pred == 1 else "Not CKD",
        probability=sample0_prob,
        method="LIME",
        local_features=lime_local_features,
        global_importance=global_importance,
    )
    lime_std_json["explainer_type"] = "LimeTabularExplainer (num_samples=500)"
    lime_std_json["sample_actual_label"] = int(y_test.iloc[sample_idx])
    save_json(XAI_DIR / "lime_results.json", lime_std_json)

    print(f"Step 10 SHAP ({explainer_name}) & LIME completed successfully.")
    return {"shap": shap_std_json, "lime": lime_std_json}


if __name__ == "__main__":
    run_xai()
