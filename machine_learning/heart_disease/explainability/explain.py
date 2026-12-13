"""
Step 9: SHAP and LIME Explainability for the selected Heart Disease model.

Explains `saved_models/heart_selected_tuned_pipeline.joblib` (Logistic Regression,
selected by Training 5-fold CV ROC-AUC = 0.9099 without test-set leakage).
Handles OneHotEncoded feature names cleanly for SHAP and uses raw-scale imputed
features with the full pipeline for LIME.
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

HEART_DIR = Path(__file__).resolve().parents[1]
if str(HEART_DIR) not in sys.path:
    sys.path.insert(0, str(HEART_DIR))

from preprocessing.preprocess import (  # noqa: E402
    ALL_FEATURES,
    get_transformed_feature_names,
    load_and_split_data,
)

import shap  # noqa: E402
from lime.lime_tabular import LimeTabularExplainer  # noqa: E402

CLASS_NAMES = ["No Heart Disease (0)", "Heart Disease (1)"]


def run_heart_explainability() -> None:
    model_path = HEART_DIR / "saved_models" / "heart_selected_tuned_pipeline.joblib"
    out_dir = HEART_DIR / "explainability"
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split_data()
    pipeline = joblib.load(model_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    transformed_names = get_transformed_feature_names(preprocessor)
    X_train_proc = pd.DataFrame(preprocessor.transform(X_train), columns=transformed_names)
    X_test_proc = pd.DataFrame(preprocessor.transform(X_test), columns=transformed_names)

    # Select a high-confidence positive test sample for local explanation
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    pos_indices = np.where(y_test.values == 1)[0]
    sample_idx = int(pos_indices[np.argmax(test_probs[pos_indices])])

    # SHAP LinearExplainer for tuned Logistic Regression
    explainer = shap.LinearExplainer(classifier, X_train_proc)
    shap_exp = explainer(X_test_proc)
    shap_exp.feature_names = transformed_names

    # Beeswarm summary
    plt.figure(figsize=(8.8, 6.2))
    shap.plots.beeswarm(shap_exp, max_display=15, show=False)
    plt.title("Heart Disease (Tuned Logistic Regression) — SHAP Summary")
    plt.tight_layout()
    plt.savefig(out_dir / "heart_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Global bar plot
    plt.figure(figsize=(8.2, 5.8))
    shap.plots.bar(shap_exp, max_display=15, show=False)
    plt.title("Heart Disease — Global Mean |SHAP| Importance (Encoded Features)")
    plt.tight_layout()
    plt.savefig(out_dir / "heart_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Local waterfall
    plt.figure(figsize=(8.8, 6.2))
    shap.plots.waterfall(shap_exp[sample_idx], max_display=12, show=False)
    plt.title(f"Heart Disease — Local SHAP Explanation (Test Sample #{sample_idx})")
    plt.tight_layout()
    plt.savefig(out_dir / "heart_shap_local.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Rank global importance
    mean_abs = np.mean(np.abs(shap_exp.values), axis=0)
    global_importance = [
        {"feature": f, "mean_abs_shap": round(float(v), 5)}
        for f, v in sorted(zip(transformed_names, mean_abs), key=lambda x: x[1], reverse=True)
    ]

    # Local SHAP contributions
    local_vals = shap_exp.values[sample_idx]
    local_shap = sorted(
        [
            {
                "feature": f,
                "shap_value": round(float(v), 5),
                "direction": "increases_heart_disease_risk" if v >= 0 else "decreases_heart_disease_risk",
            }
            for f, v in zip(transformed_names, local_vals)
        ],
        key=lambda x: abs(x["shap_value"]),
        reverse=True,
    )

    # LIME on raw feature scale using training-fitted imputers (no NaNs for LIME)
    X_train_lime = X_train.copy()
    X_test_lime = X_test.copy()
    for col in ALL_FEATURES:
        if X_train_lime[col].isnull().any() or X_test_lime[col].isnull().any():
            fill_val = float(X_train_lime[col].mode().iloc[0])
            X_train_lime[col] = X_train_lime[col].fillna(fill_val)
            X_test_lime[col] = X_test_lime[col].fillna(fill_val)

    lime_explainer = LimeTabularExplainer(
        training_data=X_train_lime.values,
        feature_names=ALL_FEATURES,
        class_names=CLASS_NAMES,
        mode="classification",
        random_state=42,
    )

    def predict_raw(arr: np.ndarray) -> np.ndarray:
        return pipeline.predict_proba(pd.DataFrame(arr, columns=ALL_FEATURES))

    lime_exp = lime_explainer.explain_instance(
        data_row=X_test_lime.iloc[sample_idx].values,
        predict_fn=predict_raw,
        num_features=10,
    )
    lime_html = out_dir / "heart_lime_explanation.html"
    lime_exp.save_to_file(str(lime_html))
    lime_list = [{"rule": r, "weight": round(float(w), 5)} for r, w in lime_exp.as_list(label=1)]

    payload = {
        "note": "Model explanations reflect feature influence on model output, not medical causation.",
        "selected_model": "Logistic Regression (C=0.1, Tuned)",
        "shap_explainer": "LinearExplainer (log-odds space)",
        "explained_test_sample": {
            "test_index": sample_idx,
            "actual_target": int(y_test.iloc[sample_idx]),
            "predicted_prob_heart_disease": round(float(test_probs[sample_idx]), 4),
            "raw_features": {
                k: None if pd.isna(v) else float(v) for k, v in X_test.iloc[sample_idx].items()
            },
        },
        "global_shap_importance": global_importance,
        "local_shap_top12": local_shap[:12],
        "local_lime_top10": lime_list,
    }
    with open(out_dir / "heart_explainability_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=" * 84)
    print("HEART DISEASE - STEP 9: SHAP & LIME EXPLAINABILITY")
    print("=" * 84)
    print(f"Explained Test Sample #{sample_idx}: Actual={int(y_test.iloc[sample_idx])}, P(1)={test_probs[sample_idx]:.4f}")
    print("\nTop 10 Global Mean |SHAP| Features:")
    for item in global_importance[:10]:
        print(f"  {item['feature']:<16}: {item['mean_abs_shap']:.5f}")
    print("\nTop LIME Rules (Label = Heart Disease (1)):")
    for item in lime_list[:8]:
        print(f"  {item['rule']:<38} -> {item['weight']:+.5f}")
    print(f"\nSaved plots, HTML, and JSON to {out_dir}")
    print("=" * 84)


if __name__ == "__main__":
    run_heart_explainability()
