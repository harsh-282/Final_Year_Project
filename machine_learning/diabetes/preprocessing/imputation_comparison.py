"""
Optional Experiment: Median Imputation vs KNN Imputation (n_neighbors=5).

Compares both imputation strategies cleanly across Random Forest, Soft Voting,
and Stacking using the exact same 80/20 stratified split (random_state=42),
fitting imputation and StandardScaler strictly inside training folds (no leakage).
Does NOT modify or replace the existing median-imputation pipeline or final model.
"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

DIABETES_DIR = Path(__file__).resolve().parents[1]
if str(DIABETES_DIR) not in sys.path:
    sys.path.insert(0, str(DIABETES_DIR))

from preprocessing.preprocess import load_and_split_data  # noqa: E402


def build_preprocessor(feature_names: list[str], strategy: str) -> ColumnTransformer:
    if strategy == "median":
        steps = [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    elif strategy == "knn":
        # Scale before KNNImputer so Euclidean distances are not dominated by Insulin/Glucose scale
        steps = [
            ("scaler_pre", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=5, weights="distance")),
            ("scaler_post", StandardScaler()),
        ]
    else:
        raise ValueError(f"Unsupported strategy: {strategy}")

    return ColumnTransformer(
        transformers=[("num", Pipeline(steps=steps), feature_names)],
        remainder="drop",
    )


def build_classifier(model_name: str):
    def base_estimators():
        return [
            ("lr", LogisticRegression(max_iter=1000, random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
            ("svm", SVC(probability=True, random_state=42)),
            ("xgb", XGBClassifier(random_state=42, eval_metric="logloss")),
        ]

    if model_name == "Random Forest":
        return RandomForestClassifier(n_estimators=100, random_state=42)
    if model_name == "Soft Voting Ensemble":
        return VotingClassifier(estimators=base_estimators(), voting="soft")
    if model_name == "Stacking Ensemble":
        return StackingClassifier(
            estimators=base_estimators(),
            final_estimator=LogisticRegression(max_iter=1000, random_state=42),
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
            stack_method="predict_proba",
            passthrough=False,
            n_jobs=1,
        )
    raise ValueError(f"Unknown model: {model_name}")


def run_imputation_comparison() -> None:
    dataset_path = DIABETES_DIR / "dataset" / "pima-indians-diabetes.csv"
    eval_dir = DIABETES_DIR / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split_data(dataset_path)
    feature_names = list(X_train.columns)
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    for strategy in ("median", "knn"):
        for model_name in ("Random Forest", "Soft Voting Ensemble", "Stacking Ensemble"):
            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(feature_names, strategy)),
                    ("classifier", build_classifier(model_name)),
                ]
            )
            cv_res = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv_strategy,
                scoring={"f1": "f1", "roc_auc": "roc_auc", "accuracy": "accuracy"},
                n_jobs=1,
            )
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]

            rows.append(
                {
                    "Imputation": "Median" if strategy == "median" else "KNN (k=5, distance)",
                    "Model": model_name,
                    "CV_Acc": round(float(np.mean(cv_res["test_accuracy"])), 4),
                    "CV_F1": round(float(np.mean(cv_res["test_f1"])), 4),
                    "CV_ROC_AUC": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                    "Test_Acc": round(float(accuracy_score(y_test, y_pred)), 4),
                    "Test_Prec": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
                    "Test_Rec": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
                    "Test_F1": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
                    "Test_ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
                    "Test_PR_AUC": round(float(average_precision_score(y_test, y_prob, pos_label=1)), 4),
                    "Test_Brier": round(float(brier_score_loss(y_test, y_prob, pos_label=1)), 4),
                }
            )

    df = pd.DataFrame(rows)
    print("=" * 96)
    print("OPTIONAL EXPERIMENT: MEDIAN IMPUTATION VS KNN IMPUTATION (k=5, distance-weighted)")
    print("=" * 96)
    print(df.to_string(index=False))

    df.to_csv(eval_dir / "imputation_comparison.csv", index=False)
    with open(eval_dir / "imputation_comparison.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print("\nSaved imputation_comparison.csv and imputation_comparison.json in evaluation/.")
    print("=" * 96)


if __name__ == "__main__":
    run_imputation_comparison()
