"""
Reusable, cached ML & XAI inference helpers for Diabetes, Heart Disease, and CKD.

Designed for CPU-based Flask backend integration:
- Loads each saved `.joblib` model and metadata once and caches them in memory.
- Caches initialized SHAP and LIME explainers so repeated requests avoid setup cost.
- Validates input feature names, counts, and order against each disease's schema.
- Keeps SHAP and LIME explanations strictly separate.
"""

import json
import math
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from shared.xai.explanation_schema import (  # noqa: E402
    build_standardized_explanation_response,
    normalize_disease_key,
)

# Disease-specific artifact locations and configuration
DISEASE_CONFIGS = {
    "diabetes": {
        "dir": ML_ROOT / "diabetes",
        "model_file": "saved_models/diabetes_final_model.joblib",
        "metadata_file": "saved_models/diabetes_model_metadata.json",
        "explain_json": "explainability/explainability_results.json",
        "dataset_file": "dataset/pima-indians-diabetes.csv",
        "class_labels": {0: "No Diabetes", 1: "Diabetes"},
        "display_model_name": "Random Forest",
    },
    "heart_disease": {
        "dir": ML_ROOT / "heart_disease",
        "model_file": "saved_models/heart_model.joblib",
        "metadata_file": "saved_models/heart_model_metadata.json",
        "explain_json": "explainability/heart_explainability_results.json",
        "dataset_file": "dataset/heart_disease_cleveland.csv",
        "class_labels": {0: "No Heart Disease", 1: "Heart Disease"},
        "display_model_name": "Logistic Regression (C=0.1)",
    },
    "ckd": {
        "dir": ML_ROOT / "ckd",
        "model_file": "saved_models/ckd_model.joblib",
        "metadata_file": "saved_models/ckd_model_metadata.json",
        "explain_json": "explainability/ckd_explainability_results.json",
        "dataset_file": "dataset/kidney_disease.csv",
        "class_labels": {0: "Not CKD", 1: "CKD"},
        "display_model_name": "Soft Voting Ensemble (Tuned)",
    },
}

_MODEL_CACHE: dict[str, dict] = {}
_SHAP_CACHE: dict[str, dict] = {}
_LIME_CACHE: dict[str, dict] = {}


def _load_disease_bundle(disease_key: str) -> dict:
    """Load and cache model, metadata, feature schema, and global importance."""
    if disease_key in _MODEL_CACHE:
        return _MODEL_CACHE[disease_key]

    cfg = DISEASE_CONFIGS[disease_key]
    base = cfg["dir"]
    model = joblib.load(base / cfg["model_file"])
    with open(base / cfg["metadata_file"], "r", encoding="utf-8") as f:
        metadata = json.load(f)

    feature_names = metadata.get("expected_input_feature_order") or metadata.get("input_feature_names")

    # Load precomputed global SHAP importance if available
    global_importance = []
    explain_path = base / cfg["explain_json"]
    if explain_path.exists():
        with open(explain_path, "r", encoding="utf-8") as f:
            ex_json = json.load(f)
        if disease_key == "diabetes":
            raw_glob = ex_json["random_forest"]["global_shap_importance"]
        elif disease_key == "heart_disease":
            raw_glob = ex_json["global_shap_importance"]
        else:
            raw_glob = ex_json["global_shap_importance_top15"]
        global_importance = [
            {"feature": item["feature"], "importance": item["mean_abs_shap"]}
            for item in raw_glob
        ]

    bundle = {
        "model": model,
        "metadata": metadata,
        "feature_names": feature_names,
        "global_importance": global_importance,
        "class_labels": cfg["class_labels"],
        "display_model_name": cfg["display_model_name"],
    }
    _MODEL_CACHE[disease_key] = bundle
    return bundle


def _prepare_raw_input_df(disease_key: str, input_data: dict, feature_names: list[str]) -> tuple[pd.DataFrame, dict]:
    """Validate and format a single input dict into a 1-row DataFrame in exact feature order."""
    if not isinstance(input_data, dict):
        raise ValueError("input_data must be a dictionary of feature values.")

    missing = [f for f in feature_names if f not in input_data]
    if missing:
        raise ValueError(f"Missing required feature(s) for {disease_key}: {missing}")

    if disease_key == "diabetes":
        zero_as_missing = {"Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"}
        raw_display = {}
        model_row = {}
        for feat in feature_names:
            val = input_data[feat]
            if val is None or str(val).strip() == "":
                raise ValueError(f"Feature '{feat}' cannot be empty for diabetes prediction.")
            fval = float(val)
            if math.isnan(fval) or math.isinf(fval) or fval < 0:
                raise ValueError(f"Feature '{feat}' must be a non-negative finite number.")
            raw_display[feat] = fval
            model_row[feat] = np.nan if (feat in zero_as_missing and fval == 0) else fval
        return pd.DataFrame([model_row], columns=feature_names), raw_display

    if disease_key == "heart_disease":
        raw_display = {}
        for feat in feature_names:
            val = input_data[feat]
            if val is None or str(val).strip() == "":
                raw_display[feat] = np.nan
            else:
                fval = float(val)
                if math.isnan(fval) or math.isinf(fval):
                    raise ValueError(f"Feature '{feat}' must be a finite number.")
                raw_display[feat] = fval
        return pd.DataFrame([raw_display], columns=feature_names), raw_display

    # CKD: supports numeric + categorical string inputs with tab/whitespace cleaning
    from ckd.preprocessing.handle_missing_values import (  # noqa: E402
        CATEGORICAL_FEATURES as CKD_CAT_COLS,
        clean_raw_input_features,
    )

    df_raw = pd.DataFrame([{f: input_data[f] for f in feature_names}], columns=feature_names)
    df_clean = clean_raw_input_features(df_raw)
    num_cols = _MODEL_CACHE[disease_key]["metadata"]["numerical_features"]
    for col in num_cols:
        val = df_clean.loc[0, col]
        if pd.isna(val):
            continue
        float(val)
    for col in CKD_CAT_COLS:
        df_clean[col] = df_clean[col].astype(object)
    raw_display = {f: input_data[f] for f in feature_names}
    return df_clean, raw_display


def _get_training_split(disease_key: str):
    """Load training split for background initialization (cached only during setup)."""
    if disease_key == "diabetes":
        from diabetes.preprocessing.preprocess import load_and_split_data

        X_train, _, _, _ = load_and_split_data(DISEASE_CONFIGS["diabetes"]["dir"] / "dataset" / "pima-indians-diabetes.csv")
        return X_train
    if disease_key == "heart_disease":
        from heart_disease.preprocessing.preprocess import load_and_split_data

        X_train, _, _, _ = load_and_split_data()
        return X_train
    from ckd.preprocessing.preprocess import load_and_split_data

    X_train, _, _, _ = load_and_split_data()
    return X_train


def _get_shap_explainer(disease_key: str) -> dict:
    """Initialize and cache the SHAP explainer and transformed feature names."""
    if disease_key in _SHAP_CACHE:
        return _SHAP_CACHE[disease_key]

    bundle = _load_disease_bundle(disease_key)
    pipeline = bundle["model"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    if disease_key == "diabetes":
        transformed_names = list(bundle["feature_names"])
        explainer = shap.TreeExplainer(classifier)
    elif disease_key == "heart_disease":
        X_train = _get_training_split("heart_disease")
        transformed_names = [n.split("__", 1)[-1] for n in preprocessor.get_feature_names_out()]
        X_train_proc = preprocessor.transform(X_train)
        explainer = shap.LinearExplainer(classifier, X_train_proc)
    else:
        X_train = _get_training_split("ckd")
        transformed_names = [n.split("__", 1)[-1] for n in preprocessor.get_feature_names_out()]
        X_train_proc = preprocessor.transform(X_train)
        # Compact 10-cluster background keeps live KernelExplainer CPU latency low
        background = shap.kmeans(X_train_proc, 10)
        explainer = shap.KernelExplainer(lambda arr: classifier.predict_proba(arr)[:, 1], background)

    entry = {
        "explainer": explainer,
        "preprocessor": preprocessor,
        "transformed_names": transformed_names,
    }
    _SHAP_CACHE[disease_key] = entry
    return entry


def _get_lime_explainer(disease_key: str) -> dict:
    """Initialize and cache the LimeTabularExplainer for a given disease."""
    if disease_key in _LIME_CACHE:
        return _LIME_CACHE[disease_key]

    bundle = _load_disease_bundle(disease_key)
    feature_names = bundle["feature_names"]
    class_names = [bundle["class_labels"][0], bundle["class_labels"][1]]
    X_train = _get_training_split(disease_key)

    if disease_key == "diabetes":
        imputer = bundle["model"].named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"]
        train_arr = imputer.transform(X_train)
        explainer = LimeTabularExplainer(
            training_data=train_arr,
            feature_names=feature_names,
            class_names=class_names,
            mode="classification",
            random_state=42,
        )
        entry = {
            "explainer": explainer,
            "imputer": imputer,
            "cat_mappings": None,
            "medians": None,
        }
    elif disease_key == "heart_disease":
        X_imp = X_train.copy()
        modes = {}
        for col in feature_names:
            fill_val = float(X_imp[col].mode().iloc[0])
            modes[col] = fill_val
            X_imp[col] = X_imp[col].fillna(fill_val)
        explainer = LimeTabularExplainer(
            training_data=X_imp.values,
            feature_names=feature_names,
            class_names=class_names,
            mode="classification",
            random_state=42,
        )
        entry = {"explainer": explainer, "imputer": None, "cat_mappings": None, "modes": modes}
    else:
        from ckd.preprocessing.handle_missing_values import CATEGORICAL_FEATURES as CKD_CAT_COLS

        X_lime = X_train.copy()
        cat_mappings = {}
        cat_indices = []
        cat_names_map = {}
        medians = {}
        modes = {}
        for col in feature_names:
            if col in CKD_CAT_COLS:
                mode_val = str(X_lime[col].mode().iloc[0])
                modes[col] = mode_val
                X_lime[col] = X_lime[col].fillna(mode_val).astype(str)
                cats = sorted(X_lime[col].unique().tolist())
                mapping = {c: i for i, c in enumerate(cats)}
                cat_mappings[col] = cats
                col_idx = feature_names.index(col)
                cat_indices.append(col_idx)
                cat_names_map[col_idx] = cats
                X_lime[col] = X_lime[col].map(mapping).astype(float)
            else:
                med_val = float(X_lime[col].median())
                medians[col] = med_val
                X_lime[col] = X_lime[col].fillna(med_val).astype(float)

        explainer = LimeTabularExplainer(
            training_data=X_lime.values,
            feature_names=feature_names,
            class_names=class_names,
            categorical_features=cat_indices,
            categorical_names=cat_names_map,
            mode="classification",
            random_state=42,
        )
        entry = {
            "explainer": explainer,
            "imputer": None,
            "cat_mappings": cat_mappings,
            "medians": medians,
            "modes": modes,
        }

    _LIME_CACHE[disease_key] = entry
    return entry


def preload_disease(disease: str, init_shap: bool = True, init_lime: bool = False) -> None:
    """Warm up model and explainer caches (intended for Flask app startup)."""
    key = normalize_disease_key(disease)
    _load_disease_bundle(key)
    if init_shap:
        _get_shap_explainer(key)
    if init_lime:
        _get_lime_explainer(key)


def get_global_feature_importance(disease: str, top_k: int = 10) -> list[dict]:
    """Return cached global SHAP feature importance for a disease."""
    key = normalize_disease_key(disease)
    bundle = _load_disease_bundle(key)
    return bundle["global_importance"][:top_k]


def generate_explanation(
    disease: str,
    input_data: dict,
    method: str = "SHAP",
    top_k: int = 10,
) -> dict:
    """
    Generate a prediction and standardized local explanation (SHAP or LIME)
    for Diabetes, Heart Disease, or CKD using cached models & explainers.
    """
    key = normalize_disease_key(disease)
    method_upper = str(method).strip().upper()
    if method_upper not in ("SHAP", "LIME"):
        raise ValueError(f"Unsupported explanation method '{method}'. Use 'SHAP' or 'LIME'.")

    bundle = _load_disease_bundle(key)
    feature_names = bundle["feature_names"]
    pipeline = bundle["model"]

    input_df, raw_display = _prepare_raw_input_df(key, input_data, feature_names)
    pred_class = int(pipeline.predict(input_df)[0])
    probs = pipeline.predict_proba(input_df)[0]
    pos_prob = float(probs[1])
    pred_label = bundle["class_labels"][pred_class]

    local_features = []

    if method_upper == "SHAP":
        shap_entry = _get_shap_explainer(key)
        X_proc = shap_entry["preprocessor"].transform(input_df)
        transformed_names = shap_entry["transformed_names"]

        if key == "diabetes":
            raw_vals = shap_entry["explainer"].shap_values(X_proc)
            if isinstance(raw_vals, list):
                vals = np.asarray(raw_vals[1])[0]
            else:
                arr = np.asarray(raw_vals)
                vals = arr[0, :, 1] if arr.ndim == 3 else arr[0]
        elif key == "heart_disease":
            vals = np.asarray(shap_entry["explainer"].shap_values(X_proc))[0]
        else:
            raw_vals = shap_entry["explainer"].shap_values(X_proc, nsamples=50, silent=True)
            if isinstance(raw_vals, list):
                vals = np.asarray(raw_vals[1])[0]
            else:
                arr = np.asarray(raw_vals)
                vals = arr[0, :, 1] if arr.ndim == 3 else arr[0]

        for feat_name, contrib in zip(transformed_names, vals):
            # Map back to original raw value when feature name matches directly
            orig_val = raw_display.get(feat_name)
            if orig_val is None and "_" in feat_name:
                base_col = feat_name.split("_", 1)[0]
                orig_val = raw_display.get(base_col)
            local_features.append(
                {
                    "feature": feat_name,
                    "value": orig_val,
                    "contribution": float(contrib),
                }
            )
        local_features.sort(key=lambda x: abs(x["contribution"]), reverse=True)

    else:
        lime_entry = _get_lime_explainer(key)
        if key == "diabetes":
            row_arr = lime_entry["imputer"].transform(input_df)[0]

            def pred_fn(arr: np.ndarray) -> np.ndarray:
                return pipeline.predict_proba(pd.DataFrame(arr, columns=feature_names))
        elif key == "heart_disease":
            row_arr = np.array(
                [lime_entry["modes"][c] if pd.isna(input_df.loc[0, c]) else float(input_df.loc[0, c]) for c in feature_names]
            )

            def pred_fn(arr: np.ndarray) -> np.ndarray:
                return pipeline.predict_proba(pd.DataFrame(arr, columns=feature_names))
        else:
            cat_mappings = lime_entry["cat_mappings"]
            row_vals = []
            for col in feature_names:
                val = input_df.loc[0, col]
                if col in cat_mappings:
                    s_val = lime_entry["modes"][col] if pd.isna(val) else str(val)
                    cats = cat_mappings[col]
                    row_vals.append(float(cats.index(s_val) if s_val in cats else 0))
                else:
                    row_vals.append(float(lime_entry["medians"][col] if pd.isna(val) else val))
            row_arr = np.array(row_vals)

            def pred_fn(arr: np.ndarray) -> np.ndarray:
                df = pd.DataFrame(arr, columns=feature_names)
                for col, cats in cat_mappings.items():
                    df[col] = df[col].round().astype(int).clip(0, len(cats) - 1).map(lambda idx: cats[idx])
                return pipeline.predict_proba(df)

        lime_exp = lime_entry["explainer"].explain_instance(
            data_row=row_arr,
            predict_fn=pred_fn,
            num_features=min(top_k, len(feature_names)),
            num_samples=500,
        )
        for rule_str, weight in lime_exp.as_list(label=1):
            # Extract base feature name from LIME rule for raw value lookup
            matched_feat = next((f for f in feature_names if f in rule_str), rule_str)
            local_features.append(
                {
                    "feature": rule_str,
                    "value": raw_display.get(matched_feat),
                    "contribution": float(weight),
                }
            )

    return build_standardized_explanation_response(
        disease=key,
        model_name=bundle["display_model_name"],
        pred_class=pred_class,
        pred_label=pred_label,
        probability=pos_prob,
        method=method_upper,
        local_features=local_features[:top_k],
        global_importance=bundle["global_importance"][:top_k],
    )
