"""
Step 7: Soft Voting Ensemble training and evaluation for PIMA Indians Diabetes.

This script:
1. Reuses the exact dataset loading, zero-as-missing handling, 80/20 stratified
   split (random_state=42), and preprocessing pipeline from Step 5/6.
2. Builds a fresh Soft Voting Classifier combining:
   - Logistic Regression
   - Random Forest
   - Support Vector Machine (SVM with probability=True)
   - XGBoost
3. Verifies that every base estimator supports predict_proba().
4. Checks probability calibration on the TRAINING SET ONLY using 5-fold
   stratified cross-validation (Brier score loss) to avoid data leakage and
   avoid assuming probability averaging automatically helps.
5. Fits the complete preprocessing + Soft Voting Ensemble pipeline on X_train
   only, evaluates once on the untouched X_test, and compares against Step 6
   individual models without modifying Step 6 files or the original CSV.
"""

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

# Ensure `machine_learning/diabetes/` is on sys.path
DIABETES_DIR = Path(__file__).resolve().parents[1]
if str(DIABETES_DIR) not in sys.path:
    sys.path.insert(0, str(DIABETES_DIR))

from preprocessing.preprocess import (  # noqa: E402
    build_preprocessing_pipeline,
    load_and_split_data,
)

# Check XGBoost availability cleanly
try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def build_base_estimators() -> list[tuple[str, object]]:
    """
    Create fresh (unfitted) base estimators matching Step 6 defaults.
    All estimators must support predict_proba() for soft voting.
    """
    if not XGBOOST_AVAILABLE:
        raise ImportError(
            "XGBoost is required for the 4-model Soft Voting Ensemble. "
            "Install it with: pip install xgboost"
        )

    estimators = [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("svm", SVC(probability=True, random_state=42)),
        ("xgb", XGBClassifier(random_state=42, eval_metric="logloss")),
    ]

    # Verify predict_proba() support on every estimator before building ensemble
    for name, est in estimators:
        if not hasattr(est, "predict_proba"):
            raise TypeError(f"Estimator '{name}' does not support predict_proba().")

    return estimators


def run_soft_voting_ensemble() -> None:
    """Train, check calibration on CV, evaluate, and save the Soft Voting Ensemble."""
    dataset_path = DIABETES_DIR / "dataset" / "pima-indians-diabetes.csv"
    saved_models_dir = DIABETES_DIR / "saved_models"
    evaluation_dir = DIABETES_DIR / "evaluation"
    step6_csv_path = evaluation_dir / "model_comparison.csv"

    saved_models_dir.mkdir(parents=True, exist_ok=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    # Record CSV metadata to confirm read-only integrity
    original_size = dataset_path.stat().st_size
    original_mtime = dataset_path.stat().st_mtime

    # 1-4. Same dataset, zero handling, and 80/20 stratified split as Step 6
    X_train, X_test, y_train, y_test = load_and_split_data(dataset_path)
    feature_names = list(X_train.columns)

    # 5-8. Build fresh base estimators and Soft Voting Classifier
    base_estimators = build_base_estimators()
    voting_clf = VotingClassifier(
        estimators=base_estimators,
        voting="soft",
    )

    ensemble_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline(feature_names)),
            ("classifier", voting_clf),
        ]
    )

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("=" * 84)
    print("PIMA INDIANS DIABETES - STEP 7: SOFT VOTING ENSEMBLE")
    print("=" * 84)
    print("Base estimators (all verified to support predict_proba):")
    print("  1. Logistic Regression")
    print("  2. Random Forest")
    print("  3. SVM (probability=True)")
    print("  4. XGBoost\n")

    # 7. Check probability calibration on TRAINING DATA ONLY via 5-fold CV Brier score
    # Lower Brier score indicates better-calibrated predicted probabilities.
    print("-" * 84)
    print("TRAINING-SET 5-FOLD CV PROBABILITY CALIBRATION CHECK (BRIER SCORE LOSS)")
    print("-" * 84)
    cv_calibration = {}
    for est_key, est_obj in base_estimators:
        est_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline(feature_names)),
                ("classifier", est_obj),
            ]
        )
        oof_probs = cross_val_predict(
            est_pipe, X_train, y_train, cv=cv_strategy, method="predict_proba"
        )[:, 1]
        brier = float(brier_score_loss(y_train, oof_probs))
        cv_calibration[est_key] = round(brier, 4)
        print(f"  {est_key.upper():<5} -> CV Brier Score: {brier:.4f}")

    ensemble_oof_probs = cross_val_predict(
        ensemble_pipeline, X_train, y_train, cv=cv_strategy, method="predict_proba"
    )[:, 1]
    ensemble_brier = float(brier_score_loss(y_train, ensemble_oof_probs))
    cv_calibration["soft_voting_ensemble"] = round(ensemble_brier, 4)
    print(f"  SOFT VOTING ENSEMBLE -> CV Brier Score: {ensemble_brier:.4f}\n")

    # 5-fold stratified CV performance on training data only
    cv_scores = cross_validate(
        ensemble_pipeline,
        X_train,
        y_train,
        cv=cv_strategy,
        scoring={"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"},
        n_jobs=1,
    )
    cv_acc_mean = float(np.mean(cv_scores["test_accuracy"]))
    cv_f1_mean = float(np.mean(cv_scores["test_f1"]))
    cv_f1_std = float(np.std(cv_scores["test_f1"]))
    cv_auc_mean = float(np.mean(cv_scores["test_roc_auc"]))

    # 9. Fit ensemble using training data only
    ensemble_pipeline.fit(X_train, y_train)

    # 10-11. Evaluate once on the untouched test data
    y_pred = ensemble_pipeline.predict(X_test)
    y_prob = ensemble_pipeline.predict_proba(X_test)[:, 1]

    test_acc = float(accuracy_score(y_test, y_pred))
    test_prec = float(precision_score(y_test, y_pred, zero_division=0))
    test_rec = float(recall_score(y_test, y_pred, zero_division=0))
    test_f1 = float(f1_score(y_test, y_pred, zero_division=0))
    test_auc = float(roc_auc_score(y_test, y_prob))
    test_brier = float(brier_score_loss(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred)
    cls_report_text = classification_report(
        y_test,
        y_pred,
        target_names=["No Diabetes (0)", "Diabetes (1)"],
        digits=4,
        zero_division=0,
    )
    cls_report_dict = classification_report(
        y_test,
        y_pred,
        target_names=["No Diabetes (0)", "Diabetes (1)"],
        output_dict=True,
        zero_division=0,
    )

    print("-" * 84)
    print("SOFT VOTING ENSEMBLE EVALUATION")
    print("-" * 84)
    print(
        f"5-Fold CV (Train) -> Acc: {cv_acc_mean:.4f} | "
        f"F1: {cv_f1_mean:.4f} (+/- {cv_f1_std:.4f}) | ROC-AUC: {cv_auc_mean:.4f}"
    )
    print(
        f"Test Set          -> Acc: {test_acc:.4f} | Prec: {test_prec:.4f} | "
        f"Rec: {test_rec:.4f} | F1: {test_f1:.4f} | ROC-AUC: {test_auc:.4f} | "
        f"Brier: {test_brier:.4f}"
    )
    print(f"Confusion Matrix [[TN, FP], [FN, TP]]: {cm.tolist()}\n")
    print("Classification Report (Test Set):")
    print(cls_report_text)

    # 13. Save fitted ensemble pipeline
    ensemble_model_path = saved_models_dir / "diabetes_soft_voting_ensemble.joblib"
    joblib.dump(ensemble_pipeline, ensemble_model_path)

    # 12 & 15. Compare against all 6 individual models from Step 6
    ensemble_row = {
        "Model": "Soft Voting Ensemble (LR+RF+SVM+XGB)",
        "CV_Acc": round(cv_acc_mean, 4),
        "CV_F1_Mean": round(cv_f1_mean, 4),
        "CV_F1_Std": round(cv_f1_std, 4),
        "CV_ROC_AUC": round(cv_auc_mean, 4),
        "Test_Acc": round(test_acc, 4),
        "Test_Precision": round(test_prec, 4),
        "Test_Recall": round(test_rec, 4),
        "Test_F1": round(test_f1, 4),
        "Test_ROC_AUC": round(test_auc, 4),
    }

    if step6_csv_path.exists():
        step6_df = pd.read_csv(step6_csv_path)
        combined_df = pd.concat(
            [step6_df, pd.DataFrame([ensemble_row])], ignore_index=True
        ).sort_values(by="Test_F1", ascending=False)
    else:
        combined_df = pd.DataFrame([ensemble_row])

    print("=" * 84)
    print("COMPARISON TABLE: INDIVIDUAL MODELS (STEP 6) VS SOFT VOTING ENSEMBLE (STEP 7)")
    print("=" * 84)
    print(combined_df.to_string(index=False))

    # 14. Save ensemble evaluation results without overwriting Step 6 files
    comparison_out = evaluation_dir / "ensemble_vs_individual_comparison.csv"
    ensemble_json_out = evaluation_dir / "ensemble_evaluation.json"

    combined_df.to_csv(comparison_out, index=False)
    with open(ensemble_json_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model": "Soft Voting Ensemble (LR + RF + SVM + XGBoost)",
                "voting": "soft",
                "saved_pipeline": str(ensemble_model_path.relative_to(DIABETES_DIR)),
                "cv_5fold": {
                    "accuracy_mean": round(cv_acc_mean, 4),
                    "f1_mean": round(cv_f1_mean, 4),
                    "f1_std": round(cv_f1_std, 4),
                    "roc_auc_mean": round(cv_auc_mean, 4),
                    "brier_scores_train_cv": cv_calibration,
                },
                "test_metrics": {
                    "accuracy": round(test_acc, 4),
                    "precision": round(test_prec, 4),
                    "recall": round(test_rec, 4),
                    "f1_score": round(test_f1, 4),
                    "roc_auc": round(test_auc, 4),
                    "brier_score": round(test_brier, 4),
                    "confusion_matrix": cm.tolist(),
                },
                "per_class_report": cls_report_dict,
            },
            f,
            indent=2,
        )

    unchanged = (
        dataset_path.stat().st_size == original_size
        and dataset_path.stat().st_mtime == original_mtime
    )
    print("\n" + "-" * 84)
    print(f"Saved ensemble pipeline : {ensemble_model_path}")
    print(f"Saved ensemble JSON     : {ensemble_json_out}")
    print(f"Saved comparison CSV    : {comparison_out}")
    print(f"Original CSV unchanged  : {unchanged}")
    print("=" * 84)


if __name__ == "__main__":
    try:
        run_soft_voting_ensemble()
    except (FileNotFoundError, ImportError, TypeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print(f"[ERROR] Ensemble training failed: {error}", file=sys.stderr)
        sys.exit(1)
