"""
Step 9: SHAP and LIME Explainability for the selected CKD model (`Soft Voting (Tuned)`).

Uses model-agnostic SHAP `KernelExplainer` on the 34 transformed features
and `LimeTabularExplainer` on the 24 original clinical features (mapping
categorical indices back to string categories before calling `pipeline.predict_proba`).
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

CKD_DIR = Path(__file__).resolve().parents[1]
if str(CKD_DIR) not in sys.path:
    sys.path.insert(0, str(CKD_DIR))

from preprocessing.handle_missing_values import CATEGORICAL_FEATURES  # noqa: E402
from preprocessing.preprocess import (  # noqa: E402
    ALL_FEATURES,
    get_transformed_feature_names,
    load_and_split_data,
)

import shap  # noqa: E402
from lime.lime_tabular import LimeTabularExplainer  # noqa: E402

CLASS_NAMES = ["Not CKD (0)", "CKD (1)"]


def run_ckd_explainability() -> None:
    model_path = CKD_DIR / "saved_models" / "ckd_selected_tuned_pipeline.joblib"
    out_dir = CKD_DIR / "explainability"
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split_data()
    pipeline = joblib.load(model_path)
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    transformed_names = get_transformed_feature_names(preprocessor)
    X_train_proc = pd.DataFrame(preprocessor.transform(X_train), columns=transformed_names)
    X_test_proc = pd.DataFrame(preprocessor.transform(X_test), columns=transformed_names)

    # Select a high-confidence positive CKD test sample
    test_probs = pipeline.predict_proba(X_test)[:, 1]
    pos_indices = np.where(y_test.values == 1)[0]
    sample_idx = int(pos_indices[np.argmax(test_probs[pos_indices])])

    # SHAP KernelExplainer for Soft Voting (Tuned)
    background = shap.sample(X_train_proc, 40, random_state=42)

    def ens_pos_proba(arr: np.ndarray) -> np.ndarray:
        return classifier.predict_proba(arr)[:, 1]

    explainer = shap.KernelExplainer(ens_pos_proba, background)
    shap_vals = explainer.shap_values(X_test_proc, nsamples=80, silent=True)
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
        base_values=np.full(len(X_test_proc), base_val),
        data=X_test_proc.values,
        feature_names=transformed_names,
    )

    plt.figure(figsize=(9.0, 6.5))
    shap.plots.beeswarm(shap_exp, max_display=15, show=False)
    plt.title("CKD (Soft Voting Tuned) — SHAP Summary (Outcome = CKD)")
    plt.tight_layout()
    plt.savefig(out_dir / "ckd_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(8.5, 6.0))
    shap.plots.bar(shap_exp, max_display=15, show=False)
    plt.title("CKD — Global Mean |SHAP| Importance (Encoded Features)")
    plt.tight_layout()
    plt.savefig(out_dir / "ckd_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9.0, 6.5))
    shap.plots.waterfall(shap_exp[sample_idx], max_display=12, show=False)
    plt.title(f"CKD — Local SHAP Explanation (Test Sample #{sample_idx})")
    plt.tight_layout()
    plt.savefig(out_dir / "ckd_shap_local.png", dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs = np.mean(np.abs(shap_exp.values), axis=0)
    global_importance = [
        {"feature": f, "mean_abs_shap": round(float(v), 5)}
        for f, v in sorted(zip(transformed_names, mean_abs), key=lambda x: x[1], reverse=True)
    ]

    local_shap = sorted(
        [
            {
                "feature": f,
                "shap_value": round(float(v), 5),
                "direction": "increases_ckd_risk" if v >= 0 else "decreases_ckd_risk",
            }
            for f, v in zip(transformed_names, shap_exp.values[sample_idx])
        ],
        key=lambda x: abs(x["shap_value"]),
        reverse=True,
    )

    # LIME: prepare imputed + integer-coded table for LimeTabularExplainer
    X_train_lime = X_train.copy()
    X_test_lime = X_test.copy()
    cat_mappings = {}
    cat_indices = []
    cat_names_map = {}

    for col in ALL_FEATURES:
        if col in CATEGORICAL_FEATURES:
            mode_val = str(X_train_lime[col].mode().iloc[0])
            X_train_lime[col] = X_train_lime[col].fillna(mode_val).astype(str)
            X_test_lime[col] = X_test_lime[col].fillna(mode_val).astype(str)
            cats = sorted(X_train_lime[col].unique().tolist())
            mapping = {cat: idx for idx, cat in enumerate(cats)}
            cat_mappings[col] = cats
            col_idx = ALL_FEATURES.index(col)
            cat_indices.append(col_idx)
            cat_names_map[col_idx] = cats
            X_train_lime[col] = X_train_lime[col].map(mapping).astype(float)
            X_test_lime[col] = X_test_lime[col].map(lambda v: mapping.get(v, 0)).astype(float)
        else:
            med_val = float(X_train_lime[col].median())
            X_train_lime[col] = X_train_lime[col].fillna(med_val).astype(float)
            X_test_lime[col] = X_test_lime[col].fillna(med_val).astype(float)

    lime_explainer = LimeTabularExplainer(
        training_data=X_train_lime.values,
        feature_names=ALL_FEATURES,
        class_names=CLASS_NAMES,
        categorical_features=cat_indices,
        categorical_names=cat_names_map,
        mode="classification",
        random_state=42,
    )

    def predict_raw_from_lime(arr: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(arr, columns=ALL_FEATURES)
        for col, cats in cat_mappings.items():
            df[col] = df[col].round().astype(int).clip(0, len(cats) - 1).map(lambda idx: cats[idx])
        return pipeline.predict_proba(df)

    lime_exp = lime_explainer.explain_instance(
        data_row=X_test_lime.iloc[sample_idx].values,
        predict_fn=predict_raw_from_lime,
        num_features=12,
    )
    lime_exp.save_to_file(str(out_dir / "ckd_lime_explanation.html"))
    lime_list = [{"rule": r, "weight": round(float(w), 5)} for r, w in lime_exp.as_list(label=1)]

    payload = {
        "note": "Model explanations reflect feature influence on model output, not medical causation.",
        "selected_model": "Soft Voting (Tuned)",
        "shap_explainer": "KernelExplainer (40-sample background, nsamples=80)",
        "explained_test_sample": {
            "test_index": sample_idx,
            "actual_target": int(y_test.iloc[sample_idx]),
            "predicted_prob_ckd": round(float(test_probs[sample_idx]), 4),
            "raw_features": {
                k: None if pd.isna(v) else (float(v) if isinstance(v, (int, float, np.floating)) else str(v))
                for k, v in X_test.iloc[sample_idx].items()
            },
        },
        "global_shap_importance_top15": global_importance[:15],
        "local_shap_top12": local_shap[:12],
        "local_lime_top12": lime_list,
    }
    with open(out_dir / "ckd_explainability_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("=" * 84)
    print("CKD - STEP 9: SHAP & LIME EXPLAINABILITY")
    print("=" * 84)
    print(f"Explained Test Sample #{sample_idx}: Actual={int(y_test.iloc[sample_idx])}, P(CKD)={test_probs[sample_idx]:.4f}")
    print("\nTop 10 Global Mean |SHAP| Features:")
    for item in global_importance[:10]:
        print(f"  {item['feature']:<18}: {item['mean_abs_shap']:.5f}")
    print("\nTop LIME Rules (Label = CKD (1)):")
    for item in lime_list[:8]:
        print(f"  {item['rule']:<38} -> {item['weight']:+.5f}")
    print(f"\nSaved plots, HTML, and JSON to {out_dir}")
    print("=" * 84)


if __name__ == "__main__":
    run_ckd_explainability()
