"""
Step 10A-B: SHAP (KernelExplainer for Stacking / TreeExplainer for tree models)
and LIME (LimeTabularExplainer) + Standardized XAI JSON for Diabetes Combined V2 (45,768 records).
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


def run_xai() -> dict:
    ensure_dirs()
    cfg = load_config()
    feature_order = cfg["feature_order"]
    X_train, X_test, y_train, y_test = get_train_test_split()

    model = joblib.load(safe_path(SAVED_MODELS_DIR / "diabetes_v2_final_model.joblib"))
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]

    with open(safe_path(REPORTS_DIR / "final_evaluation_report.json"), "r", encoding="utf-8") as f:
        final_rep = json.load(f)
    selected_name = final_rep["selected_final_model"]

    X_train_t = prep.transform(X_train)
    X_test_t = prep.transform(X_test)

    if "Random Forest" in selected_name or "XGBoost" in selected_name or "Decision Tree" in selected_name:
        explainer_name = "TreeExplainer"
        explainer = shap.TreeExplainer(clf)
        n_shap = 150
        X_explain_t = X_test_t[:n_shap]
        raw_shap = explainer.shap_values(X_explain_t)
        if isinstance(raw_shap, list):
            shap_vals_pos = np.asarray(raw_shap[1])
        else:
            arr = np.asarray(raw_shap)
            shap_vals_pos = arr[:, :, 1] if arr.ndim == 3 else arr
    else:
        explainer_name = "KernelExplainer (kmeans=25, n_explain=80)"
        background = shap.kmeans(X_train_t, 25)
        explainer = shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], background)
        n_shap = 80
        X_explain_t = X_test_t[:n_shap]
        raw_shap = explainer.shap_values(X_explain_t, nsamples=100, silent=True)
        shap_vals_pos = np.asarray(raw_shap[1] if isinstance(raw_shap, list) else raw_shap)

    mean_abs = np.mean(np.abs(shap_vals_pos), axis=0)
    global_importance = sorted(
        [{"feature": f, "importance": round(float(v), 5)} for f, v in zip(feature_order, mean_abs)],
        key=lambda x: x["importance"],
        reverse=True,
    )

    plt.figure(figsize=(8.5, 5.5))
    shap.summary_plot(shap_vals_pos, X_explain_t, feature_names=feature_order, show=False)
    plt.title(f"SHAP Summary Plot — Diabetes Combined V2 ({selected_name})")
    plt.tight_layout()
    plt.savefig(safe_path(XAI_PLOTS_DIR / "shap_summary.png"), dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8, 5))
    shap.summary_plot(shap_vals_pos, X_explain_t, feature_names=feature_order, plot_type="bar", show=False)
    plt.title(f"SHAP Global Feature Importance — Diabetes Combined V2 ({selected_name})")
    plt.tight_layout()
    plt.savefig(safe_path(XAI_PLOTS_DIR / "shap_bar.png"), dpi=150, bbox_inches="tight")
    plt.close()

    sample_idx = 0
    sample0_row = X_test.iloc[sample_idx]
    sample0_pred = int(model.predict(X_test.iloc[[sample_idx]])[0])
    sample0_prob = float(model.predict_proba(X_test.iloc[[sample_idx]])[0, 1])

    shap_local_features = sorted(
        [
            {"feature": f, "value": sample0_row[f], "contribution": float(val)}
            for f, val in zip(feature_order, shap_vals_pos[sample_idx])
        ],
        key=lambda x: abs(x["contribution"]),
        reverse=True,
    )

    top_local = shap_local_features[::-1]
    plt.figure(figsize=(8, 4.5))
    colors = ["#dc2626" if x["contribution"] >= 0 else "#0d9488" for x in top_local]
    plt.barh([x["feature"] for x in top_local], [x["contribution"] for x in top_local], color=colors)
    plt.axvline(0, color="black", lw=0.8)
    plt.title(f"Local SHAP (Sample 0 | Pred={sample0_pred}, P={sample0_prob:.3f})")
    plt.xlabel("SHAP Contribution")
    plt.tight_layout()
    plt.savefig(safe_path(XAI_PLOTS_DIR / "shap_local_sample0.png"), dpi=150)
    plt.close()

    shap_std_json = build_standardized_explanation_response(
        disease="diabetes",
        model_name=selected_name,
        pred_class=sample0_pred,
        pred_label="Diabetes" if sample0_pred == 1 else "No Diabetes",
        probability=sample0_prob,
        method="SHAP",
        local_features=shap_local_features,
        global_importance=global_importance,
    )
    shap_std_json["explainer_type"] = explainer_name
    shap_std_json["sample_actual_label"] = int(y_test.iloc[sample_idx])
    save_json(XAI_DIR / "shap_results.json", shap_std_json)

    # LIME TabularExplainer on raw 8-feature space (median-imputed for LIME sampling)
    train_medians = X_train.median()
    X_train_lime = X_train.fillna(train_medians)

    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train_lime.to_numpy(dtype=float),
        feature_names=feature_order,
        class_names=["No Diabetes", "Diabetes"],
        mode="classification",
        random_state=42,
    )

    def lime_predict_fn(arr: np.ndarray) -> np.ndarray:
        df_in = pd.DataFrame(arr, columns=feature_order)
        return model.predict_proba(df_in)

    sample0_arr = sample0_row.fillna(train_medians).to_numpy(dtype=float)
    lime_exp = lime_explainer.explain_instance(
        data_row=sample0_arr,
        predict_fn=lime_predict_fn,
        num_features=8,
        num_samples=500,
    )

    lime_local_features = [
        {"feature": feature_order[idx], "value": sample0_row[feature_order[idx]], "contribution": float(w)}
        for idx, w in lime_exp.local_exp[1]
    ]

    fig = lime_exp.as_pyplot_figure(label=1)
    fig.set_size_inches(8, 4.5)
    plt.title(f"LIME Local Explanation (Sample 0 | Pred={sample0_pred}, P={sample0_prob:.3f})")
    plt.tight_layout()
    plt.savefig(safe_path(XAI_PLOTS_DIR / "lime_local_sample0.png"), dpi=150)
    plt.close()

    lime_std_json = build_standardized_explanation_response(
        disease="diabetes",
        model_name=selected_name,
        pred_class=sample0_pred,
        pred_label="Diabetes" if sample0_pred == 1 else "No Diabetes",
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
