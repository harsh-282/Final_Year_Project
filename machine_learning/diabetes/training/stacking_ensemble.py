"""
Stacking Ensemble training and metadata export for the PIMA Indians Diabetes dataset.

Base estimators:
1. Logistic Regression
2. Random Forest
3. Support Vector Machine (SVM with probability=True)
4. XGBoost

Meta-learner:
- Logistic Regression (trained strictly on out-of-fold predicted probabilities
  via 5-fold StratifiedKFold inside StackingClassifier).

Reuses the exact dataset, zero-as-missing handling, 80/20 stratified split
(random_state=42), and preprocessing pipeline from `preprocessing/preprocess.py`.
Does NOT modify existing saved models, evaluation files, or the original CSV.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

DIABETES_DIR = Path(__file__).resolve().parents[1]
if str(DIABETES_DIR) not in sys.path:
    sys.path.insert(0, str(DIABETES_DIR))

from preprocessing.preprocess import (  # noqa: E402
    TARGET_COLUMN,
    build_preprocessing_pipeline,
    load_and_split_data,
)

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise ImportError(
        "XGBoost is required for the Stacking Ensemble. Install with: pip install xgboost"
    ) from exc


def build_stacking_pipeline(feature_names: list[str]) -> Pipeline:
    """Build a fresh leakage-free preprocessing + StackingClassifier pipeline."""
    base_estimators = [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("svm", SVC(probability=True, random_state=42)),
        ("xgb", XGBClassifier(random_state=42, eval_metric="logloss")),
    ]

    for name, est in base_estimators:
        if not hasattr(est, "predict_proba"):
            raise TypeError(f"Base estimator '{name}' does not support predict_proba().")

    stack_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    meta_learner = LogisticRegression(max_iter=1000, random_state=42)

    stacking_clf = StackingClassifier(
        estimators=base_estimators,
        final_estimator=meta_learner,
        cv=stack_cv,
        stack_method="predict_proba",
        passthrough=False,
        n_jobs=1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline(feature_names)),
            ("classifier", stacking_clf),
        ]
    )


def run_stacking_ensemble() -> None:
    """Train, cross-validate on train only, evaluate on test, and save stacking artifacts."""
    dataset_path = DIABETES_DIR / "dataset" / "pima-indians-diabetes.csv"
    saved_models_dir = DIABETES_DIR / "saved_models"
    saved_models_dir.mkdir(parents=True, exist_ok=True)

    orig_stat = (dataset_path.stat().st_size, dataset_path.stat().st_mtime)

    X_train, X_test, y_train, y_test = load_and_split_data(dataset_path)
    feature_names = list(X_train.columns)

    stacking_pipeline = build_stacking_pipeline(feature_names)
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("=" * 84)
    print("PIMA INDIANS DIABETES - STACKING ENSEMBLE TRAINING & EVALUATION")
    print("=" * 84)
    print("Base estimators : Logistic Regression, Random Forest, SVM, XGBoost")
    print("Meta-learner    : Logistic Regression (out-of-fold predict_proba, 5-fold StratifiedKFold)")
    print(f"Train samples   : {len(X_train)} | Held-out test samples: {len(X_test)}\n")

    # Outer 5-fold stratified CV on training set only (zero data leakage)
    cv_scores = cross_validate(
        build_stacking_pipeline(feature_names),
        X_train,
        y_train,
        cv=outer_cv,
        scoring={
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
        },
        n_jobs=1,
    )

    cv_metrics = {
        "cv_accuracy_mean": round(float(np.mean(cv_scores["test_accuracy"])), 4),
        "cv_precision_mean": round(float(np.mean(cv_scores["test_precision"])), 4),
        "cv_recall_mean": round(float(np.mean(cv_scores["test_recall"])), 4),
        "cv_f1_mean": round(float(np.mean(cv_scores["test_f1"])), 4),
        "cv_f1_std": round(float(np.std(cv_scores["test_f1"])), 4),
        "cv_roc_auc_mean": round(float(np.mean(cv_scores["test_roc_auc"])), 4),
        "cv_roc_auc_std": round(float(np.std(cv_scores["test_roc_auc"])), 4),
    }

    # Fit final stacking pipeline strictly on X_train
    stacking_pipeline.fit(X_train, y_train)

    # Evaluate once on the untouched held-out test set
    y_pred = stacking_pipeline.predict(X_test)
    y_prob = stacking_pipeline.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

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

    cls_report_text = classification_report(
        y_test,
        y_pred,
        target_names=["No Diabetes (0)", "Diabetes (1)"],
        digits=4,
        zero_division=0,
    )

    print(
        f"[Training 5-Fold CV] Acc: {cv_metrics['cv_accuracy_mean']:.4f} | "
        f"Prec: {cv_metrics['cv_precision_mean']:.4f} | "
        f"Rec: {cv_metrics['cv_recall_mean']:.4f} | "
        f"F1: {cv_metrics['cv_f1_mean']:.4f} (+/- {cv_metrics['cv_f1_std']:.4f}) | "
        f"ROC-AUC: {cv_metrics['cv_roc_auc_mean']:.4f} (+/- {cv_metrics['cv_roc_auc_std']:.4f})"
    )
    print(
        f"[Held-Out Test Set]  Acc: {test_metrics['accuracy']:.4f} | "
        f"Prec: {test_metrics['precision']:.4f} | "
        f"Rec: {test_metrics['recall']:.4f} | "
        f"F1: {test_metrics['f1_score']:.4f} | "
        f"ROC-AUC: {test_metrics['roc_auc']:.4f} | "
        f"PR-AUC: {test_metrics['pr_auc']:.4f} | "
        f"Brier: {test_metrics['brier_score']:.4f}"
    )
    print(f"Confusion Matrix [[TN, FP], [FN, TP]]: {test_metrics['confusion_matrix']}\n")
    print("Classification Report (Held-Out Test Set):")
    print(cls_report_text)

    model_path = saved_models_dir / "diabetes_stacking_ensemble.joblib"
    metadata_path = saved_models_dir / "diabetes_stacking_metadata.json"

    joblib.dump(stacking_pipeline, model_path)

    metadata = {
        "project_name": (
            "An AI-Assisted Clinical Decision Support Framework Using Ensemble ML "
            "for Chronic Disease Prediction"
        ),
        "disease_module": "diabetes",
        "dataset_name": "pima-indians-diabetes.csv",
        "model_name": "Stacking Ensemble (LR + RF + SVM + XGBoost -> Meta LR)",
        "model_filename": model_path.name,
        "base_estimators": ["LogisticRegression", "RandomForestClassifier", "SVC", "XGBClassifier"],
        "meta_learner": "LogisticRegression",
        "stack_method": "predict_proba",
        "inner_cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "input_feature_names": feature_names,
        "target_column": TARGET_COLUMN,
        "class_labels": {"0": "No Diabetes (0)", "1": "Diabetes (1)"},
        "train_test_split": {
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "test_size": 0.20,
            "random_state": 42,
            "stratified": True,
        },
        "training_5fold_cv": cv_metrics,
        "held_out_test": test_metrics,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "disclaimer": "Academic research prototype only. Not medically validated.",
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    unchanged = (dataset_path.stat().st_size, dataset_path.stat().st_mtime) == orig_stat
    print("-" * 84)
    print(f"Saved stacking model    : {model_path}")
    print(f"Saved stacking metadata : {metadata_path}")
    print(f"Original CSV unchanged  : {unchanged}")
    print("=" * 84)


if __name__ == "__main__":
    try:
        run_stacking_ensemble()
    except Exception as error:
        print(f"[ERROR] Stacking training failed: {error}", file=sys.stderr)
        sys.exit(1)
