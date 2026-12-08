"""
Individual ML model training and evaluation module for the PIMA Indians Diabetes dataset.

This script:
1. Loads the raw dataset (read-only) and performs a stratified 80/20 split.
2. Builds complete Scikit-learn pipelines (median imputation + StandardScaler + classifier)
   to prevent data leakage during both cross-validation and test evaluation.
3. Runs 5-fold Stratified Cross-Validation on the training set only.
4. Fits each pipeline on the full training set, evaluates on the test set
   (Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion Matrix, and
   per-class metrics for class imbalance transparency).
5. Saves every fitted pipeline (.joblib) in `saved_models/` and evaluation
   reports (CSV + JSON) in `evaluation/`.
"""

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Ensure `machine_learning/diabetes/` is on sys.path so we can reuse preprocess.py
DIABETES_DIR = Path(__file__).resolve().parents[1]
if str(DIABETES_DIR) not in sys.path:
    sys.path.insert(0, str(DIABETES_DIR))

from preprocessing.preprocess import (  # noqa: E402
    build_preprocessing_pipeline,
    load_and_split_data,
)

# Check whether XGBoost is installed and report clearly if missing
try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def get_candidate_models() -> dict:
    """
    Return the baseline classification models with sensible default hyperparameters.
    No extensive hyperparameter tuning is performed at this stage.
    """
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBClassifier(
            random_state=42,
            eval_metric="logloss",
        )
    else:
        print(
            "[WARNING] XGBoost is not installed in this Python environment.\n"
            "          To include XGBoost, install it with: pip install xgboost\n"
            "          Continuing with the 5 Scikit-learn models...\n"
        )

    return models


def slugify_model_name(name: str) -> str:
    """Convert a display model name into a clean filename-safe slug."""
    return name.lower().replace(" ", "_").replace("-", "_")


def evaluate_models() -> None:
    """Train, cross-validate, evaluate, and persist all diabetes baseline models."""
    dataset_path = DIABETES_DIR / "dataset" / "pima-indians-diabetes.csv"
    saved_models_dir = DIABETES_DIR / "saved_models"
    evaluation_dir = DIABETES_DIR / "evaluation"

    saved_models_dir.mkdir(parents=True, exist_ok=True)
    evaluation_dir.mkdir(parents=True, exist_ok=True)

    # Record original CSV metadata to verify read-only integrity
    original_size = dataset_path.stat().st_size
    original_mtime = dataset_path.stat().st_mtime

    # 1-4. Load dataset, mark unrecorded zeros as NaN, and split 80/20 stratified
    X_train, X_test, y_train, y_test = load_and_split_data(dataset_path)
    feature_names = list(X_train.columns)

    print("=" * 82)
    print("PIMA INDIANS DIABETES - INDIVIDUAL MODEL TRAINING & EVALUATION")
    print("=" * 82)
    print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(
        f"Training class counts -> 0 (No Diabetes): {int((y_train == 0).sum())}, "
        f"1 (Diabetes): {int((y_train == 1).sum())}"
    )
    print(
        f"Test class counts     -> 0 (No Diabetes): {int((y_test == 0).sum())}, "
        f"1 (Diabetes): {int((y_test == 1).sum())}\n"
    )

    models = get_candidate_models()
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scoring = {
        "accuracy": "accuracy",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    comparison_rows = []
    detailed_results = []

    for model_name, classifier in models.items():
        # 5. Build a complete pipeline (imputer + scaler + classifier)
        # Preprocessing is fit separately inside each CV fold to avoid data leakage.
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline(feature_names)),
                ("classifier", classifier),
            ]
        )

        # 9. 5-fold stratified cross-validation on training data only
        cv_scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv_strategy,
            scoring=cv_scoring,
            n_jobs=1,
        )

        # Fit the complete pipeline on the full training set
        pipeline.fit(X_train, y_train)

        # Evaluate on the held-out test set
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        test_accuracy = float(accuracy_score(y_test, y_pred))
        test_precision = float(precision_score(y_test, y_pred, zero_division=0))
        test_recall = float(recall_score(y_test, y_pred, zero_division=0))
        test_f1 = float(f1_score(y_test, y_pred, zero_division=0))
        test_roc_auc = float(roc_auc_score(y_test, y_prob))
        cm = confusion_matrix(y_test, y_pred)

        # Capture both classes' performance explicitly for class-imbalance review
        class_report = classification_report(
            y_test,
            y_pred,
            target_names=["No Diabetes (0)", "Diabetes (1)"],
            output_dict=True,
            zero_division=0,
        )

        # 11. Save each fitted complete pipeline using Joblib
        model_filename = f"{slugify_model_name(model_name)}_pipeline.joblib"
        model_path = saved_models_dir / model_filename
        joblib.dump(pipeline, model_path)

        cv_acc_mean = float(np.mean(cv_scores["test_accuracy"]))
        cv_f1_mean = float(np.mean(cv_scores["test_f1"]))
        cv_f1_std = float(np.std(cv_scores["test_f1"]))
        cv_auc_mean = float(np.mean(cv_scores["test_roc_auc"]))

        comparison_rows.append(
            {
                "Model": model_name,
                "CV_Acc": round(cv_acc_mean, 4),
                "CV_F1_Mean": round(cv_f1_mean, 4),
                "CV_F1_Std": round(cv_f1_std, 4),
                "CV_ROC_AUC": round(cv_auc_mean, 4),
                "Test_Acc": round(test_accuracy, 4),
                "Test_Precision": round(test_precision, 4),
                "Test_Recall": round(test_recall, 4),
                "Test_F1": round(test_f1, 4),
                "Test_ROC_AUC": round(test_roc_auc, 4),
            }
        )

        detailed_results.append(
            {
                "model": model_name,
                "saved_pipeline": str(model_path.relative_to(DIABETES_DIR)),
                "cv_5fold": {
                    "accuracy_mean": round(cv_acc_mean, 4),
                    "f1_mean": round(cv_f1_mean, 4),
                    "f1_std": round(cv_f1_std, 4),
                    "roc_auc_mean": round(cv_auc_mean, 4),
                },
                "test_metrics": {
                    "accuracy": round(test_accuracy, 4),
                    "precision": round(test_precision, 4),
                    "recall": round(test_recall, 4),
                    "f1_score": round(test_f1, 4),
                    "roc_auc": round(test_roc_auc, 4),
                    "confusion_matrix": cm.tolist(),
                },
                "per_class_report": class_report,
            }
        )

        print(f"--- {model_name} ---")
        print(
            f"5-Fold CV -> Acc: {cv_acc_mean:.4f} | "
            f"F1: {cv_f1_mean:.4f} (+/- {cv_f1_std:.4f}) | "
            f"ROC-AUC: {cv_auc_mean:.4f}"
        )
        print(
            f"Test Set  -> Acc: {test_accuracy:.4f} | Prec: {test_precision:.4f} | "
            f"Rec: {test_recall:.4f} | F1: {test_f1:.4f} | ROC-AUC: {test_roc_auc:.4f}"
        )
        print(f"Confusion Matrix [[TN, FP], [FN, TP]]: {cm.tolist()}")
        print(
            f"Class 0 (No Diabetes) -> Prec: {class_report['No Diabetes (0)']['precision']:.4f}, "
            f"Rec: {class_report['No Diabetes (0)']['recall']:.4f}, "
            f"F1: {class_report['No Diabetes (0)']['f1-score']:.4f}"
        )
        print(
            f"Class 1 (Diabetes)    -> Prec: {class_report['Diabetes (1)']['precision']:.4f}, "
            f"Rec: {class_report['Diabetes (1)']['recall']:.4f}, "
            f"F1: {class_report['Diabetes (1)']['f1-score']:.4f}"
        )
        print(f"Saved pipeline: {model_path.name}\n")

    # 10. Display comparison table sorted by test F1-score descending
    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by="Test_F1", ascending=False
    )
    print("=" * 82)
    print("MODEL COMPARISON TABLE (SORTED BY TEST F1-SCORE)")
    print("=" * 82)
    print(comparison_df.to_string(index=False))

    # 12. Save evaluation results in machine_learning/diabetes/evaluation/
    csv_out = evaluation_dir / "model_comparison.csv"
    json_out = evaluation_dir / "evaluation_results.json"
    comparison_df.to_csv(csv_out, index=False)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(detailed_results, f, indent=2)

    unchanged = (
        dataset_path.stat().st_size == original_size
        and dataset_path.stat().st_mtime == original_mtime
    )
    print("\n" + "-" * 82)
    print(f"Saved comparison CSV : {csv_out}")
    print(f"Saved detailed JSON  : {json_out}")
    print(f"Original CSV unchanged: {unchanged}")
    print("=" * 82)


if __name__ == "__main__":
    try:
        evaluate_models()
    except FileNotFoundError as error:
        print(f"[ERROR] {error}", file=sys.stderr)
        sys.exit(1)
    except Exception as error:
        print(f"[ERROR] Training failed: {error}", file=sys.stderr)
        sys.exit(1)
