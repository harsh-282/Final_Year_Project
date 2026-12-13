"""
Step 7: Ensemble Learning for Heart Disease (Cleveland).

Implements:
A. Soft Voting Classifier (LR + RF + SVM(probability=True) + XGBoost)
B. Stacking Classifier (LR + RF + SVM(probability=True) + XGBoost -> Meta LR)
"""

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from xgboost import XGBClassifier

HEART_DIR = Path(__file__).resolve().parents[1]
if str(HEART_DIR) not in sys.path:
    sys.path.insert(0, str(HEART_DIR))

from preprocessing.preprocess import (  # noqa: E402
    build_preprocessing_pipeline,
    load_and_split_data,
)


def make_base_estimators() -> list[tuple[str, object]]:
    return [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42)),
        ("svm", SVC(probability=True, random_state=42)),
        ("xgb", XGBClassifier(random_state=42, eval_metric="logloss")),
    ]


def run_ensembles() -> None:
    saved_dir = HEART_DIR / "saved_models"
    eval_dir = HEART_DIR / "evaluation"
    saved_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    ensembles = {
        "Soft Voting Ensemble": (
            VotingClassifier(estimators=make_base_estimators(), voting="soft"),
            "heart_soft_voting_ensemble.joblib",
        ),
        "Stacking Ensemble": (
            StackingClassifier(
                estimators=make_base_estimators(),
                final_estimator=LogisticRegression(max_iter=1000, random_state=42),
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                stack_method="predict_proba",
                passthrough=False,
                n_jobs=1,
            ),
            "heart_stacking_ensemble.joblib",
        ),
    }

    rows = []
    details = []
    print("=" * 90)
    print("HEART DISEASE - STEP 7: SOFT VOTING & STACKING ENSEMBLES")
    print("=" * 90)

    for name, (clf, filename) in ensembles.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline()),
                ("classifier", clf),
            ]
        )
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

        model_path = saved_dir / filename
        joblib.dump(pipe, model_path)

        row = {
            "Model": name,
            "CV_Acc": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "CV_Prec": round(float(np.mean(cv_res["test_precision"])), 4),
            "CV_Rec": round(float(np.mean(cv_res["test_recall"])), 4),
            "CV_F1": round(float(np.mean(cv_res["test_f1"])), 4),
            "CV_ROC_AUC": round(float(np.mean(cv_res["test_roc_auc"])), 4),
            "Test_Acc": round(float(accuracy_score(y_test, y_pred)), 4),
            "Test_Prec": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "Test_Rec": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "Test_F1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "Test_ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            "Test_PR_AUC": round(float(average_precision_score(y_test, y_prob)), 4),
            "Test_Brier": round(float(brier_score_loss(y_test, y_prob)), 4),
        }
        rows.append(row)
        details.append({**row, "confusion_matrix": cm, "saved_file": filename})

    df_out = pd.DataFrame(rows)
    print(df_out.to_string(index=False))

    with open(eval_dir / "heart_ensemble_results.json", "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)
    df_out.to_csv(eval_dir / "heart_ensemble_comparison.csv", index=False)
    print(f"\nSaved ensemble models & reports to {eval_dir}")
    print("=" * 90)


if __name__ == "__main__":
    run_ensembles()
