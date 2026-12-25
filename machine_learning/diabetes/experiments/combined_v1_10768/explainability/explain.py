"""
Step 10 (Part A): SHAP & LIME Explainability for Combined Diabetes V1 (`Stacking (Tuned)`).
Saves SHAP plots, LIME HTML, JSON reports, and standardized XAI JSON output.
"""

import json
from pathlib import Path
import sys
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

EXP_DIR = Path(__file__).resolve().parents[1]
ML_ROOT = EXP_DIR.parents[2]
for p in (str(EXP_DIR), str(ML_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from preprocessing.handle_missing_values import FEATURE_ORDER  # noqa: E402
from preprocessing.preprocess import load_and_split_combined  # noqa: E402
from shared.xai.explanation_schema import build_standardized_explanation_response  # noqa: E402

SAVED_DIR = EXP_DIR / "saved_models"
EXPLAIN_DIR = EXP_DIR / "explainability"
PLOTS_DIR = EXPLAIN_DIR / "plots"
CLASS_NAMES = ["No Diabetes (0)", "Diabetes (1)"]


def run_explainability() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = joblib.load(SAVED_DIR / "selected_final.joblib")
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_train, X_test, _, y_test = load_and_split_combined()
    X_train_proc = pd.DataFrame(preprocessor.transform(X_train), columns=FEATURE_ORDER)
    X_test_proc = pd.DataFrame(preprocessor.transform(X_test), columns=FEATURE_ORDER)

    # Select a clear positive test sample (actual=1, high predicted probability)
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    pos_idx = np.where(y_test.values == 1)[0]
    sample_idx = int(pos_idx[np.argmax(test_probs[pos_idx])])

    # Use 200 test samples (always including sample_idx) for KernelExplainer global summary
    rng = np.random.default_rng(42)
    eval_indices = sorted(set(rng.choice(len(X_test_proc), size=min(200, len(X_test_proc)), replace=False).tolist() + [sample_idx]))
    local_pos_in_subset = eval_indices.index(sample_idx)
    X_shap_subset = X_test_proc.iloc[eval_indices]

    background = shap.kmeans(X_train_proc, 25)
    explainer = shap.KernelExplainer(lambda arr: classifier.predict_proba(arr)[:, 1], background)
    shap_vals = explainer.shap_values(X_shap_subset, nsamples=80, silent=True)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]
    shap_vals = np.asarray(shap_vals)
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]

    base_val = float(
        explainer.expected_value[1]
        if np.ndim(explainer.expected_value) > 0
        else explainer.expected_value
    )
    shap_exp = shap.Explanation(
        values=shap_vals,
        base_values=np.full(len(X_shap_subset), base_val),
        data=X_shap_subset.values,
        feature_names=FEATURE_ORDER,
    )

    plt.figure(figsize=(8.5, 5.5))
    shap.plots.beeswarm(shap_exp, max_display=8, show=False)
    plt.title("Combined Diabetes V1 (Stacking Tuned) — SHAP Summary")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8.0, 5.0))
    shap.plots.bar(shap_exp, max_display=8, show=False)
    plt.title("Combined Diabetes V1 — Global Mean |SHAP| Importance")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8.5, 5.5))
    shap.plots.waterfall(shap_exp[local_pos_in_subset], max_display=8, show=False)
    plt.title(f"Combined Diabetes V1 — Local SHAP (Test Sample #{sample_idx})")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_local.png", dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs = np.mean(np.abs(shap_exp.values), axis=0)
    global_importance = [
        {"feature": f, "importance": round(float(v), 5)}
        for f, v in sorted(zip(FEATURE_ORDER, mean_abs), key=lambda x: x[1], reverse=True)
    ]

    local_shap_features = [
        {
            "feature": f,
            "value": None if pd.isna(X_test.iloc[sample_idx][f]) else float(X_test.iloc[sample_idx][f]),
            "contribution": round(float(v), 5),
        }
        for f, v in zip(FEATURE_ORDER, shap_exp.values[local_pos_in_subset])
    ]
    local_shap_features.sort(key=lambda x: abs(x["contribution"]), reverse=True)

    # LIME on median-imputed raw-scale features
    imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    X_train_raw_imp = imputer.transform(X_train)
    X_test_raw_imp = imputer.transform(X_test)

    lime_explainer = LimeTabularExplainer(
        training_data=X_train_raw_imp,
        feature_names=FEATURE_ORDER,
        class_names=CLASS_NAMES,
        mode="classification",
        random_state=42,
    )
    lime_exp = lime_explainer.explain_instance(
        data_row=X_test_raw_imp[sample_idx],
        predict_fn=lambda arr: pipeline.predict_proba(pd.DataFrame(arr, columns=FEATURE_ORDER)),
        num_features=8,
        num_samples=500,
    )
    lime_exp.save_to_file(str(PLOTS_DIR / "lime_explanation.html"))

    lime_features = []
    for rule_str, w in lime_exp.as_list(label=1):
        matched = next((f for f in FEATURE_ORDER if f in rule_str), rule_str)
        raw_v = X_test.iloc[sample_idx].get(matched)
        lime_features.append(
            {
                "feature": rule_str,
                "value": None if raw_v is None or pd.isna(raw_v) else float(raw_v),
                "contribution": round(float(w), 5),
            }
        )

    pred_class = int(pipeline.predict(X_test.iloc[[sample_idx]])[0])
    pred_prob = float(test_probs[sample_idx])
    pred_label = "No Diabetes" if pred_class == 0 else "Diabetes"

    shap_std = build_standardized_explanation_response(
        disease="diabetes",
        model_name="Stacking (Tuned)",
        pred_class=pred_class,
        pred_label=pred_label,
        probability=pred_prob,
        method="SHAP",
        local_features=local_shap_features,
        global_importance=global_importance,
    )
    lime_std = build_standardized_explanation_response(
        disease="diabetes",
        model_name="Stacking (Tuned)",
        pred_class=pred_class,
        pred_label=pred_label,
        probability=pred_prob,
        method="LIME",
        local_features=lime_features,
        global_importance=global_importance,
    )

    with open(EXPLAIN_DIR / "shap_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "test_sample_index": sample_idx,
                "actual_outcome": int(y_test.iloc[sample_idx]),
                "shap_subset_size": len(X_shap_subset),
                "standardized_response": shap_std,
            },
            f,
            indent=2,
        )
    with open(EXPLAIN_DIR / "lime_results.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "test_sample_index": sample_idx,
                "actual_outcome": int(y_test.iloc[sample_idx]),
                "standardized_response": lime_std,
            },
            f,
            indent=2,
        )

    print("=" * 84)
    print("COMBINED DIABETES V1 - STEP 10A: SHAP & LIME EXPLAINABILITY")
    print("=" * 84)
    print(f"Explained Test Sample #{sample_idx}: Actual={int(y_test.iloc[sample_idx])}, P(1)={pred_prob:.4f}")
    print("Top Global SHAP Features:")
    for item in global_importance:
        print(f"  {item['feature']:<26}: {item['importance']:.5f}")
    print(f"Saved plots & JSONs in {EXPLAIN_DIR}")
    print("=" * 84)


if __name__ == "__main__":
    run_explainability()
