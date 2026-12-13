"""
Fair Three-Model Comparison: Random Forest vs Soft Voting Ensemble vs Stacking Ensemble.

Loads all three already-trained pipelines without modifying or retraining them,
evaluates them on the exact same held-out test split (154 rows, random_state=42),
reproduces 5-fold stratified CV on training data only via unfitted clones, and
saves CSV, JSON, ROC curve, PR curve, and confusion matrix plots.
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

DIABETES_DIR = Path(__file__).resolve().parents[1]
if str(DIABETES_DIR) not in sys.path:
    sys.path.insert(0, str(DIABETES_DIR))

from preprocessing.preprocess import load_and_split_data  # noqa: E402

CLASS_NAMES = ["No Diabetes (0)", "Diabetes (1)"]


def run_three_model_comparison() -> None:
    dataset_path = DIABETES_DIR / "dataset" / "pima-indians-diabetes.csv"
    saved_dir = DIABETES_DIR / "saved_models"
    eval_dir = DIABETES_DIR / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split_data(dataset_path)

    model_paths = {
        "Random Forest": saved_dir / "random_forest_pipeline.joblib",
        "Soft Voting Ensemble": saved_dir / "diabetes_soft_voting_ensemble.joblib",
        "Stacking Ensemble": saved_dir / "diabetes_stacking_ensemble.joblib",
    }

    models = {name: joblib.load(path) for name, path in model_paths.items()}
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows = []
    detailed = {}
    plot_data = {}

    print("=" * 90)
    print("FAIR THREE-MODEL COMPARISON: RANDOM FOREST VS SOFT VOTING VS STACKING")
    print("=" * 90)

    for name, pipeline in models.items():
        cv_res = cross_validate(
            clone(pipeline), X_train, y_train, cv=cv_strategy, scoring=scoring, n_jobs=1
        )
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        cls_dict = classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        )

        cv_metrics = {
            "cv_accuracy": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "cv_precision": round(float(np.mean(cv_res["test_precision"])), 4),
            "cv_recall": round(float(np.mean(cv_res["test_recall"])), 4),
            "cv_f1_mean": round(float(np.mean(cv_res["test_f1"])), 4),
            "cv_f1_std": round(float(np.std(cv_res["test_f1"])), 4),
            "cv_roc_auc": round(float(np.mean(cv_res["test_roc_auc"])), 4),
        }

        test_metrics = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_prob, pos_label=1)), 4),
            "brier_score": round(float(brier_score_loss(y_test, y_prob, pos_label=1)), 4),
            "confusion_matrix": cm.tolist(),
        }

        rows.append(
            {
                "Model": name,
                "CV_Acc": cv_metrics["cv_accuracy"],
                "CV_F1_Mean": cv_metrics["cv_f1_mean"],
                "CV_F1_Std": cv_metrics["cv_f1_std"],
                "CV_ROC_AUC": cv_metrics["cv_roc_auc"],
                "Test_Acc": test_metrics["accuracy"],
                "Test_Prec": test_metrics["precision"],
                "Test_Rec": test_metrics["recall"],
                "Test_F1": test_metrics["f1_score"],
                "Test_ROC_AUC": test_metrics["roc_auc"],
                "Test_PR_AUC": test_metrics["pr_auc"],
                "Test_Brier": test_metrics["brier_score"],
            }
        )
        detailed[name] = {
            "training_5fold_cv": cv_metrics,
            "held_out_test": test_metrics,
            "classification_report": cls_dict,
        }
        plot_data[name] = {"y_prob": y_prob, "metrics": test_metrics}

    comp_df = pd.DataFrame(rows)
    print(comp_df.to_string(index=False))

    comp_df.to_csv(eval_dir / "three_model_comparison.csv", index=False)
    with open(eval_dir / "three_model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": dataset_path.name,
                "split": {"train": int(len(X_train)), "test": int(len(X_test)), "random_state": 42},
                "models": detailed,
            },
            f,
            indent=2,
        )

    # ROC Curve Comparison
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, info in plot_data.items():
        fpr, tpr, _ = roc_curve(y_test, info["y_prob"], pos_label=1)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {info['metrics']['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Random Baseline")
    ax.set_title("Three-Model ROC Curve Comparison — Diabetes (Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(eval_dir / "three_model_roc_curve.png", dpi=150)
    plt.close(fig)

    # PR Curve Comparison
    prevalence = float(np.mean(y_test == 1))
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, info in plot_data.items():
        prec, rec, _ = precision_recall_curve(y_test, info["y_prob"], pos_label=1)
        ax.plot(rec, prec, lw=2, label=f"{name} (AP = {info['metrics']['pr_auc']:.4f})")
    ax.axhline(prevalence, linestyle="--", color="gray", lw=1.2, label=f"Prevalence ({prevalence:.4f})")
    ax.set_title("Three-Model Precision-Recall Comparison — Diabetes (Outcome = 1)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(eval_dir / "three_model_precision_recall_curve.png", dpi=150)
    plt.close(fig)

    # Side-by-side 3-panel Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    cmaps = ["Blues", "Greens", "Oranges"]
    for ax, (name, info), cmap in zip(axes, plot_data.items(), cmaps):
        disp = ConfusionMatrixDisplay(
            confusion_matrix=np.array(info["metrics"]["confusion_matrix"]),
            display_labels=CLASS_NAMES,
        )
        disp.plot(ax=ax, cmap=cmap, values_format="d", colorbar=False)
        ax.set_title(name)
    fig.suptitle("Held-Out Test Confusion Matrices — Three-Model Comparison")
    fig.tight_layout()
    fig.savefig(eval_dir / "three_model_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # Individual Stacking Confusion Matrix
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=np.array(plot_data["Stacking Ensemble"]["metrics"]["confusion_matrix"]),
        display_labels=CLASS_NAMES,
    )
    disp.plot(ax=ax, cmap="Oranges", values_format="d", colorbar=False)
    ax.set_title("Stacking Ensemble — Confusion Matrix (Test Set)")
    fig.tight_layout()
    fig.savefig(eval_dir / "stacking_confusion_matrix.png", dpi=150)
    plt.close(fig)

    print("\nSaved CSV, JSON, and 4 comparison plots to evaluation/.")
    print("=" * 90)


if __name__ == "__main__":
    run_three_model_comparison()
