"""
Build `consolidated_model_metrics.csv` directly from saved evaluation reports
for Diabetes, Heart Disease, and CKD without inventing any missing values.
"""

import json
from pathlib import Path
import pandas as pd

ML_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = ML_ROOT / "shared" / "reports"


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_consolidated_csv() -> None:
    rows = []

    # 1. Diabetes (Baseline 6 models + Soft Voting + Stacking)
    diab_dir = ML_ROOT / "diabetes" / "evaluation"
    diab_ind = load_json(diab_dir / "evaluation_results.json")
    diab_three = load_json(diab_dir / "three_model_comparison.json")["models"]

    for item in diab_ind:
        name = item["model"]
        cv = item["cv_5fold"]
        tm = item["test_metrics"]
        # Use exact PR-AUC / Brier from three_model_comparison if available (Random Forest)
        pr_auc = diab_three["Random Forest"]["held_out_test"]["pr_auc"] if name == "Random Forest" else None
        brier = diab_three["Random Forest"]["held_out_test"]["brier_score"] if name == "Random Forest" else None
        rows.append(
            {
                "Disease": "Diabetes",
                "Model": name,
                "Stage": "Baseline",
                "Selected_Final": name == "Random Forest",
                "CV_Accuracy": cv["accuracy_mean"],
                "CV_F1": cv["f1_mean"],
                "CV_ROC_AUC": cv["roc_auc_mean"],
                "Test_Accuracy": tm["accuracy"],
                "Test_Precision": tm["precision"],
                "Test_Recall": tm["recall"],
                "Test_F1": tm["f1_score"],
                "Test_ROC_AUC": tm["roc_auc"],
                "Test_PR_AUC": pr_auc,
                "Test_Brier_Score": brier,
            }
        )

    for ens_name in ("Soft Voting Ensemble", "Stacking Ensemble"):
        info = diab_three[ens_name]
        cv = info["training_5fold_cv"]
        tm = info["held_out_test"]
        rows.append(
            {
                "Disease": "Diabetes",
                "Model": ens_name,
                "Stage": "Ensemble",
                "Selected_Final": False,
                "CV_Accuracy": cv["cv_accuracy"],
                "CV_F1": cv["cv_f1_mean"],
                "CV_ROC_AUC": cv["cv_roc_auc"],
                "Test_Accuracy": tm["accuracy"],
                "Test_Precision": tm["precision"],
                "Test_Recall": tm["recall"],
                "Test_F1": tm["f1_score"],
                "Test_ROC_AUC": tm["roc_auc"],
                "Test_PR_AUC": tm["pr_auc"],
                "Test_Brier_Score": tm["brier_score"],
            }
        )

    # 2. Heart Disease (Tuned 8 models from heart_final_evaluation.json)
    heart_eval = load_json(ML_ROOT / "heart_disease" / "evaluation" / "heart_final_evaluation.json")
    heart_selected = heart_eval["selected_model_by_cv_roc_auc"]
    for name, info in heart_eval["models"].items():
        m = info["metrics"]
        rows.append(
            {
                "Disease": "Heart Disease",
                "Model": name,
                "Stage": "Tuned Ensemble" if "Voting" in name or "Stacking" in name else "Tuned",
                "Selected_Final": name == heart_selected,
                "CV_Accuracy": m["CV_Acc"],
                "CV_F1": m["CV_F1"],
                "CV_ROC_AUC": m["CV_ROC_AUC"],
                "Test_Accuracy": m["Test_Acc"],
                "Test_Precision": m["Test_Prec"],
                "Test_Recall": m["Test_Rec"],
                "Test_F1": m["Test_F1"],
                "Test_ROC_AUC": m["Test_ROC_AUC"],
                "Test_PR_AUC": m["Test_PR_AUC"],
                "Test_Brier_Score": m["Test_Brier"],
            }
        )

    # 3. CKD (Tuned 8 models from ckd_final_evaluation.json)
    ckd_eval = load_json(ML_ROOT / "ckd" / "evaluation" / "ckd_final_evaluation.json")
    ckd_selected = ckd_eval["selected_model_by_cv"]
    for name, info in ckd_eval["models"].items():
        m = info["metrics"]
        rows.append(
            {
                "Disease": "CKD",
                "Model": name,
                "Stage": "Tuned Ensemble" if "Voting" in name or "Stacking" in name else "Tuned",
                "Selected_Final": name == ckd_selected,
                "CV_Accuracy": m["CV_Acc"],
                "CV_F1": m["CV_F1"],
                "CV_ROC_AUC": m["CV_ROC_AUC"],
                "Test_Accuracy": m["Test_Acc"],
                "Test_Precision": m["Test_Prec"],
                "Test_Recall": m["Test_Rec"],
                "Test_F1": m["Test_F1"],
                "Test_ROC_AUC": m["Test_ROC_AUC"],
                "Test_PR_AUC": m["Test_PR_AUC"],
                "Test_Brier_Score": m["Test_Brier"],
            }
        )

    df = pd.DataFrame(rows)
    out_csv = REPORTS_DIR / "consolidated_model_metrics.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} rows to {out_csv}")


if __name__ == "__main__":
    build_consolidated_csv()
