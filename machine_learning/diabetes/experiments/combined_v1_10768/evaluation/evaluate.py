"""
Step 9 (Part B): Fair Final Evaluation & Model Selection
Comparing:
1. Best Tuned Individual Model
2. Tuned Soft Voting Ensemble
3. Tuned Stacking Ensemble

Generates comparison CSV, JSON, ROC curves, PR curves, and confusion matrices.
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
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from preprocessing.handle_missing_values import REPORTS_DIR  # noqa: E402
from preprocessing.preprocess import load_and_split_combined  # noqa: E402

SAVED_DIR = EXP_DIR / "saved_models"
PLOTS_DIR = EXP_DIR / "evaluation" / "plots"
CLASS_NAMES = ["No Diabetes (0)", "Diabetes (1)"]


def run_final_evaluation() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(REPORTS_DIR / "tuning_metadata.json", "r", encoding="utf-8") as f:
        tune_meta = json.load(f)
    best_ind_name = tune_meta["best_tuned_individual_model"]

    X_train, X_test, y_train, y_test = load_and_split_combined()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    candidates = {
        f"{best_ind_name} (Tuned)": joblib.load(SAVED_DIR / "tuned_best_ind.joblib"),
        "Soft Voting (Tuned)": joblib.load(SAVED_DIR / "tuned_voting.joblib"),
        "Stacking (Tuned)": joblib.load(SAVED_DIR / "tuned_stacking.joblib"),
    }

    rows = []
    details = {}
    plot_cache = {}

    print("=" * 94)
    print("COMBINED DIABETES V1 - STEP 9B: FINAL CANDIDATE EVALUATION")
    print("=" * 94)

    for name, pipe in candidates.items():
        cv_res = cross_validate(clone(pipe), X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        cls_dict = classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        )

        row = {
            "Model": name,
            "CV_Accuracy": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "CV_Accuracy_Std": round(float(np.std(cv_res["test_accuracy"])), 4),
            "CV_F1": round(float(np.mean(cv_res["test_f1"])), 4),
            "CV_F1_Std": round(float(np.std(cv_res["test_f1"])), 4),
            "CV_ROC_AUC": round(float(np.mean(cv_res["test_roc_auc"])), 4),
            "CV_ROC_AUC_Std": round(float(np.std(cv_res["test_roc_auc"])), 4),
            "Test_Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Test_Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "Test_Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "Test_F1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "Test_ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            "Test_PR_AUC": round(float(average_precision_score(y_test, y_prob)), 4),
            "Brier_Score": round(float(brier_score_loss(y_test, y_prob)), 4),
        }
        rows.append(row)
        details[name] = {
            "metrics": row,
            "confusion_matrix": cm.tolist(),
            "classification_report": cls_dict,
        }
        plot_cache[name] = {"y_prob": y_prob, "cm": cm, "row": row}

    comp_df = pd.DataFrame(rows).sort_values(by=["CV_ROC_AUC", "CV_F1"], ascending=False)
    print(comp_df.to_string(index=False))

    # Select final model strictly by Training CV ROC-AUC + CV F1
    selected_name = str(comp_df.iloc[0]["Model"])
    print(f"\nSelected Final Model (by Training CV ROC-AUC & CV F1): {selected_name}")
    joblib.dump(candidates[selected_name], SAVED_DIR / "selected_final.joblib")

    comp_df.to_csv(REPORTS_DIR / "final_model_comparison.csv", index=False)
    with open(REPORTS_DIR / "final_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_final_model": selected_name,
                "split": {"train": int(len(X_train)), "test": int(len(X_test)), "random_state": 42},
                "models": details,
            },
            f,
            indent=2,
        )

    # ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, info in plot_cache.items():
        fpr, tpr, _ = roc_curve(y_test, info["y_prob"], pos_label=1)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC={info['row']['Test_ROC_AUC']:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_title("Combined Diabetes V1 — ROC Curves (Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "roc_curve_comparison.png", dpi=150)
    plt.close(fig)

    # PR Curves
    prevalence = float(np.mean(y_test == 1))
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, info in plot_cache.items():
        prec, rec, _ = precision_recall_curve(y_test, info["y_prob"], pos_label=1)
        ax.plot(rec, prec, lw=2, label=f"{name} (AP={info['row']['Test_PR_AUC']:.4f})")
    ax.axhline(prevalence, linestyle="--", color="gray", lw=1, label=f"Prevalence ({prevalence:.4f})")
    ax.set_title("Combined Diabetes V1 — Precision-Recall Curves (Test Set)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "pr_curve_comparison.png", dpi=150)
    plt.close(fig)

    # 3-panel Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    cmaps = ["Blues", "Greens", "Oranges"]
    for ax, (name, info), cmap in zip(axes, plot_cache.items(), cmaps):
        disp = ConfusionMatrixDisplay(confusion_matrix=info["cm"], display_labels=CLASS_NAMES)
        disp.plot(ax=ax, cmap=cmap, values_format="d", colorbar=False)
        ax.set_title(name, fontsize=10)
    fig.suptitle("Combined Diabetes V1 — Held-Out Test Confusion Matrices")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    print(f"Saved evaluation report and plots in {PLOTS_DIR}")
    print("=" * 94)


if __name__ == "__main__":
    run_final_evaluation()
