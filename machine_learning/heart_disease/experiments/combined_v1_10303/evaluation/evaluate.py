"""
Step 9 Evaluation Plots: ROC Curve, Precision-Recall Curve, and Confusion Matrices
for Best Tuned Individual vs. Soft Voting (Tuned) vs. Stacking (Tuned).
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import (
    ENSEMBLE_MODELS_DIR,
    INDIVIDUAL_MODELS_DIR,
    PLOTS_DIR,
    REPORTS_DIR,
    ensure_dirs,
    get_train_test_split,
    safe_path,
)


def run_evaluation_plots() -> None:
    ensure_dirs()
    _, X_test, _, y_test = get_train_test_split()

    with open(safe_path(REPORTS_DIR / "final_evaluation_report.json"), "r", encoding="utf-8") as f:
        final_rep = json.load(f)
    best_indiv_name = final_rep["best_tuned_individual"]
    indiv_fname = best_indiv_name.lower().replace(" ", "_") + "_tuned.joblib"

    models = {
        f"{best_indiv_name} (Tuned)": joblib.load(safe_path(INDIVIDUAL_MODELS_DIR / indiv_fname)),
        "Soft Voting (Tuned)": joblib.load(safe_path(ENSEMBLE_MODELS_DIR / "soft_voting_tuned.joblib")),
        "Stacking (Tuned)": joblib.load(safe_path(ENSEMBLE_MODELS_DIR / "stacking_tuned.joblib")),
    }

    # 1. ROC Curves
    plt.figure(figsize=(7, 5.5))
    for label, mdl in models.items():
        y_prob = mdl.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves — Heart Disease Combined V1 (n=2,061 test)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "final_roc_curve.png"), dpi=150)
    plt.close()

    # 2. Precision-Recall Curves
    plt.figure(figsize=(7, 5.5))
    for label, mdl in models.items():
        y_prob = mdl.predict_proba(X_test)[:, 1]
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        ap = average_precision_score(y_test, y_prob)
        plt.plot(rec, prec, lw=2, label=f"{label} (PR-AUC = {ap:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves — Heart Disease Combined V1")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "final_pr_curve.png"), dpi=150)
    plt.close()

    # 3. Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (label, mdl) in zip(axes, models.items()):
        y_pred = mdl.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        ConfusionMatrixDisplay(cm, display_labels=["No Disease", "Heart Disease"]).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(label, fontsize=10)
    plt.suptitle("Confusion Matrices — Heart Disease Combined V1 (Held-Out Test)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(safe_path(PLOTS_DIR / "final_cms.png"), dpi=150)
    plt.close()
    print("Step 9 evaluation plots generated successfully.")


if __name__ == "__main__":
    run_evaluation_plots()
