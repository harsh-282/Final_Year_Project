"""
CPU Latency Benchmark & End-to-End Verification for Shared XAI Helpers.

Measures separately:
1. Model loading time (cold)
2. Prediction time (warm)
3. SHAP explanation time (warm cached explainer)
4. LIME explanation time (warm cached explainer)
5. Total end-to-end explanation generation time (warm)

Saves:
- machine_learning/shared/reports/xai_latency_report.json
- machine_learning/shared/reports/standardized_explanation_examples.json
"""

import json
from pathlib import Path
import sys
import time
import joblib

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from shared.xai.explanation_helpers import (  # noqa: E402
    DISEASE_CONFIGS,
    _load_disease_bundle,
    _prepare_raw_input_df,
    generate_explanation,
    preload_disease,
)
from shared.xai.explanation_schema import build_history_record  # noqa: E402

REPORTS_DIR = ML_ROOT / "shared" / "reports"

SYNTHETIC_SAMPLES = {
    "diabetes": {
        "Pregnancies": 6,
        "Glucose": 168,
        "BloodPressure": 74,
        "SkinThickness": 35,
        "Insulin": 190,
        "BMI": 34.8,
        "DiabetesPedigreeFunction": 0.627,
        "Age": 50,
    },
    "heart_disease": {
        "age": 62,
        "sex": 1,
        "cp": 4,
        "trestbps": 148,
        "chol": 270,
        "fbs": 0,
        "restecg": 2,
        "thalach": 125,
        "exang": 1,
        "oldpeak": 2.4,
        "slope": 2,
        "ca": 2,
        "thal": 7,
    },
    "ckd": {
        "age": 62,
        "bp": 90,
        "sg": 1.010,
        "al": 3,
        "su": 2,
        "rbc": "abnormal",
        "pc": "abnormal",
        "pcc": "present",
        "ba": "notpresent",
        "bgr": 240,
        "bu": 78,
        "sc": 3.4,
        "sod": 128,
        "pot": 5.3,
        "hemo": 9.8,
        "pcv": "29",
        "wc": "10400",
        "rc": "3.8",
        "htn": "yes",
        "dm": "yes",
        "cad": "no",
        "appet": "poor",
        "pe": "yes",
        "ane": "yes",
    },
}


def run_benchmark_and_verify() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    latency_results = {}
    examples = {}

    print("=" * 88)
    print("WEEK 5 & 6: XAI VERIFICATION & CPU LATENCY BENCHMARK")
    print("=" * 88)

    for disease, sample in SYNTHETIC_SAMPLES.items():
        cfg = DISEASE_CONFIGS[disease]

        # 1. Measure cold model loading time directly
        t0 = time.perf_counter()
        _ = joblib.load(cfg["dir"] / cfg["model_file"])
        model_load_ms = (time.perf_counter() - t0) * 1000.0

        # Warm up bundle + SHAP + LIME explainers (one-time startup cost)
        t_init0 = time.perf_counter()
        preload_disease(disease, init_shap=True, init_lime=True)
        explainer_init_ms = (time.perf_counter() - t_init0) * 1000.0

        bundle = _load_disease_bundle(disease)
        input_df, _ = _prepare_raw_input_df(disease, sample, bundle["feature_names"])

        # 2. Measure warm prediction time (predict + predict_proba)
        t_pred0 = time.perf_counter()
        _ = bundle["model"].predict(input_df)
        _ = bundle["model"].predict_proba(input_df)
        predict_ms = (time.perf_counter() - t_pred0) * 1000.0

        # 3. Measure warm SHAP explanation time (total generate_explanation with SHAP)
        t_shap0 = time.perf_counter()
        shap_resp = generate_explanation(disease, sample, method="SHAP", top_k=8)
        shap_total_ms = (time.perf_counter() - t_shap0) * 1000.0
        shap_only_ms = max(0.0, shap_total_ms - predict_ms)

        # 4. Measure warm LIME explanation time (total generate_explanation with LIME)
        t_lime0 = time.perf_counter()
        lime_resp = generate_explanation(disease, sample, method="LIME", top_k=8)
        lime_total_ms = (time.perf_counter() - t_lime0) * 1000.0
        lime_only_ms = max(0.0, lime_total_ms - predict_ms)

        # Verify JSON serializability & schema consistency
        for resp, expected_method in [(shap_resp, "SHAP"), (lime_resp, "LIME")]:
            _ = json.dumps(resp)
            assert resp["disease"] == disease
            assert resp["explanation"]["method"] == expected_method
            assert 0.0 <= resp["prediction"]["probability"] <= 1.0
            assert len(resp["explanation"]["features"]) > 0
            assert len(resp["global_feature_importance"]) > 0

        latency_results[disease] = {
            "model_load_cold_ms": round(model_load_ms, 2),
            "explainer_init_cold_ms": round(explainer_init_ms, 2),
            "prediction_warm_ms": round(predict_ms, 2),
            "shap_explanation_warm_ms": round(shap_only_ms, 2),
            "shap_total_warm_ms": round(shap_total_ms, 2),
            "shap_under_2s_target": shap_total_ms < 2000.0,
            "lime_explanation_warm_ms": round(lime_only_ms, 2),
            "lime_total_warm_ms": round(lime_total_ms, 2),
            "lime_under_2s_target": lime_total_ms < 2000.0,
        }

        examples[disease] = {
            "shap_example": shap_resp,
            "lime_example": lime_resp,
            "history_record_example": build_history_record(shap_resp, top_n=5),
        }

        print(
            f"[{disease:<13}] Load={model_load_ms:6.1f}ms | Pred={predict_ms:5.1f}ms | "
            f"SHAP={shap_total_ms:6.1f}ms (<2s: {shap_total_ms < 2000}) | "
            f"LIME={lime_total_ms:6.1f}ms (<2s: {lime_total_ms < 2000})"
        )

    # Verify invalid input rejection
    try:
        generate_explanation("diabetes", {"Glucose": 120}, method="SHAP")
        raise AssertionError("Should reject missing features")
    except ValueError:
        print("[PASS] Missing features rejected cleanly")

    try:
        generate_explanation("diabetes", SYNTHETIC_SAMPLES["diabetes"], method="UNKNOWN")
        raise AssertionError("Should reject unsupported method")
    except ValueError:
        print("[PASS] Unsupported explanation method rejected cleanly")

    with open(REPORTS_DIR / "xai_latency_report.json", "w", encoding="utf-8") as f:
        json.dump(latency_results, f, indent=2)
    with open(REPORTS_DIR / "standardized_explanation_examples.json", "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2)

    print(f"\nSaved latency report & standardized examples to {REPORTS_DIR}")
    print("=" * 88)


if __name__ == "__main__":
    run_benchmark_and_verify()
