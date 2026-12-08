"""
Step 8: Model Evaluation and Validation for the PIMA Indians Diabetes dataset.

Evaluates the two already-trained pipelines without modifying or retraining them:
1. Random Forest (`saved_models/random_forest_pipeline.joblib`)
2. Soft Voting Ensemble (`saved_models/diabetes_soft_voting_ensemble.joblib`)

Computes held-out test metrics, reproduces 5-fold stratified cross-validation
on training data only using unfitted clones, and saves comparison tables and
ROC / Precision-Recall / Confusion Matrix plots in `evaluation/`.
"""

import json
from pathlib import Path
import sys
import joblib
import matplotlib

# Use non-interactive backend so plots render cleanly without a GUI window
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

# Ensure `machine_learning/diabetes/` is on sys.path
DIABETES_DIR = Path(__file__).resolve().parents[1]
if str(DIABETES_DIR) not in sys.path:
    sys.path.insert(0, str(DIABETES_DIR))

from preprocessing.preprocess import load_and_split_data  # noqa: E402

POSITIVE_LABEL = 1
CLASS_NAMES = ["No Diabetes (0)", "Diabetes (1)"]


def load_saved_pipeline(model_path: Path):
    """Load an already-trained Joblib pipeline and verify it exists."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model file not found: {model_path}\n"
            "Run training/train.py and training/ensemble.py first."
        )
    return joblib.load(model_path)


def compute_training_cv_metrics(pipeline, X_train, y_train) -> dict:
    """
    Reproduce 5-fold stratified cross-validation on TRAINING DATA ONLY
    using an unfitted clone so the saved pipeline is never modified.
    """
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    scores = cross_validate(
        clone(pipeline),
        X_train,
        y_train,
        cv=cv_strategy,
        scoring=scoring,
        n_jobs=1,
    )
    return {
        "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
        "cv_precision_mean": round(float(np.mean(scores["test_precision"])), 4),
        "cv_recall_mean": round(float(np.mean(scores["test_recall"])), 4),
        "cv_f1_mean": round(float(np.mean(scores["test_f1"])), 4),
        "cv_f1_std": round(float(np.std(scores["test_f1"])), 4),
        "cv_roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
    }


def evaluate_on_test_set(pipeline, X_test, y_test) -> dict:
    """Evaluate a fitted pipeline once on the untouched held-out test set."""
    y_pred = pipeline.predict(X_test)
    # Probability of positive class (Outcome = 1)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    cls_dict = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    cls_text = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    return {
        "y_pred": y_pred,
        "y_prob": y_prob,
        "metrics": {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(
                float(precision_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)),
                4,
            ),
            "recall": round(
                float(recall_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)),
                4,
            ),
            "f1_score": round(
                float(f1_score(y_test, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)),
                4,
            ),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "pr_auc": round(
                float(average_precision_score(y_test, y_prob, pos_label=POSITIVE_LABEL)),
                4,
            ),
            "brier_score": round(
                float(brier_score_loss(y_test, y_prob, pos_label=POSITIVE_LABEL)),
                4,
            ),
            "confusion_matrix": cm.tolist(),
        },
        "classification_report_dict": cls_dict,
        "classification_report_text": cls_text,
    }


def save_roc_curve_plot(results_map: dict, y_test, output_path: Path) -> None:
    """Plot and save the ROC curve comparing both models."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, res in results_map.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"], pos_label=POSITIVE_LABEL)
        auc_val = res["metrics"]["roc_auc"]
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (ROC-AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Random Baseline (AUC = 0.50)")
    ax.set_title("ROC Curve — Diabetes Prediction (Held-Out Test Set)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_pr_curve_plot(results_map: dict, y_test, output_path: Path) -> None:
    """Plot and save the Precision-Recall curve comparing both models."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    prevalence = float(np.mean(y_test == POSITIVE_LABEL))

    for name, res in results_map.items():
        precision_vals, recall_vals, _ = precision_recall_curve(
            y_test, res["y_prob"], pos_label=POSITIVE_LABEL
        )
        pr_auc = res["metrics"]["pr_auc"]
        ax.plot(
            recall_vals,
            precision_vals,
            linewidth=2,
            label=f"{name} (AP = {pr_auc:.4f})",
        )

    ax.axhline(
        y=prevalence,
        linestyle="--",
        color="gray",
        linewidth=1.2,
        label=f"Positive Prevalence ({prevalence:.4f})",
    )
    ax.set_title("Precision-Recall Curve — Diabetes Prediction (Outcome = 1)")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix_plot(
    cm_list: list, title: str, output_path: Path, cmap: str = "Blues"
) -> None:
    """Plot and save a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=np.array(cm_list),
        display_labels=CLASS_NAMES,
    )
    disp.plot(ax=ax, cmap=cmap, values_format="d", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_evaluation() -> None:
    """Run complete validation and save tables, JSON report, and plots."""
    dataset_path = DIABETES_DIR / "dataset" / "pima-indians-diabetes.csv"
    rf_path = DIABETES_DIR / "saved_models" / "random_forest_pipeline.joblib"
    ens_path = DIABETES_DIR / "saved_models" / "diabetes_soft_voting_ensemble.joblib"
    eval_dir = DIABETES_DIR / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Record file metadata to verify neither CSV nor saved models are modified
    csv_stat = (dataset_path.stat().st_size, dataset_path.stat().st_mtime)
    rf_stat = (rf_path.stat().st_size, rf_path.stat().st_mtime)
    ens_stat = (ens_path.stat().st_size, ens_path.stat().st_mtime)

    # 1-3. Reproduce exact stratified 80/20 split (random_state=42)
    X_train, X_test, y_train, y_test = load_and_split_data(dataset_path)

    # 4. Load the two already-trained pipelines without refitting
    models = {
        "Random Forest": load_saved_pipeline(rf_path),
        "Soft Voting Ensemble": load_saved_pipeline(ens_path),
    }

    print("=" * 84)
    print("PIMA INDIANS DIABETES - STEP 8: FINAL MODEL EVALUATION & VALIDATION")
    print("=" * 84)
    print(f"Training Set: {len(X_train)} samples | Held-Out Test Set: {len(X_test)} samples")
    print(f"Test Positive Class (Outcome = 1): {int((y_test == 1).sum())} / {len(y_test)}\n")

    test_results = {}
    cv_results = {}
    comparison_rows = []

    for model_name, pipeline in models.items():
        # Training-set 5-fold CV (unfitted clone, zero test leakage)
        cv_metrics = compute_training_cv_metrics(pipeline, X_train, y_train)
        cv_results[model_name] = cv_metrics

        # Held-out test-set evaluation
        test_res = evaluate_on_test_set(pipeline, X_test, y_test)
        test_results[model_name] = test_res
        tm = test_res["metrics"]

        print(f"=== {model_name} ===")
        print(
            f"[Training 5-Fold CV] Acc: {cv_metrics['cv_accuracy_mean']:.4f} | "
            f"Prec: {cv_metrics['cv_precision_mean']:.4f} | "
            f"Rec: {cv_metrics['cv_recall_mean']:.4f} | "
            f"F1: {cv_metrics['cv_f1_mean']:.4f} (+/- {cv_metrics['cv_f1_std']:.4f}) | "
            f"ROC-AUC: {cv_metrics['cv_roc_auc_mean']:.4f}"
        )
        print(
            f"[Held-Out Test Set]  Acc: {tm['accuracy']:.4f} | "
            f"Prec: {tm['precision']:.4f} | Rec: {tm['recall']:.4f} | "
            f"F1: {tm['f1_score']:.4f} | ROC-AUC: {tm['roc_auc']:.4f} | "
            f"PR-AUC: {tm['pr_auc']:.4f} | Brier: {tm['brier_score']:.4f}"
        )
        print(f"Confusion Matrix [[TN, FP], [FN, TP]]: {tm['confusion_matrix']}")
        print("Classification Report (Held-Out Test Set):")
        print(test_res["classification_report_text"])

        comparison_rows.append(
            {
                "Model": model_name,
                "CV_Accuracy": cv_metrics["cv_accuracy_mean"],
                "CV_F1_Mean": cv_metrics["cv_f1_mean"],
                "CV_F1_Std": cv_metrics["cv_f1_std"],
                "CV_ROC_AUC": cv_metrics["cv_roc_auc_mean"],
                "Test_Accuracy": tm["accuracy"],
                "Test_Precision": tm["precision"],
                "Test_Recall": tm["recall"],
                "Test_F1": tm["f1_score"],
                "Test_ROC_AUC": tm["roc_auc"],
                "Test_PR_AUC": tm["pr_auc"],
                "Test_Brier_Score": tm["brier_score"],
            }
        )

    # Save comparison CSV
    comparison_df = pd.DataFrame(comparison_rows)
    csv_out = eval_dir / "final_model_comparison.csv"
    comparison_df.to_csv(csv_out, index=False)

    print("=" * 84)
    print("FINAL COMPARISON TABLE (TRAINING CV VS HELD-OUT TEST SET)")
    print("=" * 84)
    print(comparison_df.to_string(index=False))

    # Save detailed JSON report
    json_out = eval_dir / "final_model_evaluation.json"
    json_payload = {
        "dataset": "pima-indians-diabetes.csv",
        "split": {
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "test_size": 0.20,
            "random_state": 42,
            "stratified": True,
            "positive_label": POSITIVE_LABEL,
        },
        "models": {
            name: {
                "training_5fold_cv": cv_results[name],
                "held_out_test": test_results[name]["metrics"],
                "per_class_test_report": test_results[name]["classification_report_dict"],
            }
            for name in models
        },
    }
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(json_payload, f, indent=2)

    # Generate and save all 4 required plots
    roc_out = eval_dir / "roc_curve.png"
    pr_out = eval_dir / "precision_recall_curve.png"
    rf_cm_out = eval_dir / "random_forest_confusion_matrix.png"
    ens_cm_out = eval_dir / "soft_voting_confusion_matrix.png"

    save_roc_curve_plot(test_results, y_test, roc_out)
    save_pr_curve_plot(test_results, y_test, pr_out)
    save_confusion_matrix_plot(
        test_results["Random Forest"]["metrics"]["confusion_matrix"],
        "Random Forest — Confusion Matrix (Test Set)",
        rf_cm_out,
        cmap="Blues",
    )
    save_confusion_matrix_plot(
        test_results["Soft Voting Ensemble"]["metrics"]["confusion_matrix"],
        "Soft Voting Ensemble — Confusion Matrix (Test Set)",
        ens_cm_out,
        cmap="Greens",
    )

    # Integrity checks
    csv_unchanged = (dataset_path.stat().st_size, dataset_path.stat().st_mtime) == csv_stat
    models_unchanged = (
        (rf_path.stat().st_size, rf_path.stat().st_mtime) == rf_stat
        and (ens_path.stat().st_size, ens_path.stat().st_mtime) == ens_stat
    )

    print("\n" + "-" * 84)
    print("GENERATED FILES IN evaluation/:")
    for p in [json_out, csv_out, roc_out, pr_out, rf_cm_out, ens_cm_out]:
        print(f"  - {p.name}")
    print(f"Original CSV unchanged  : {csv_unchanged}")
    print(f"Saved models unchanged  : {models_unchanged}")
    print("=" * 84)


if __name__ == "__main__":
    try:
        run_evaluation()
    except FileNotFoundError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print(f"[ERROR] Evaluation failed: {error}", file=sys.stderr)
        sys.exit(1)
