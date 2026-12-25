"""
Step 7: Soft Voting Ensemble for Diabetes Combined Dataset (Version 1).
Combines Logistic Regression, Random Forest, SVM (probability=True), and XGBoost.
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

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from preprocessing.handle_missing_values import FEATURE_ORDER, REPORTS_DIR  # noqa: E402
from preprocessing.preprocess import (  # noqa: E402
    build_preprocessing_pipeline,
    load_and_split_combined,
)

ENS_DIR = EXP_DIR / "saved_models" / "ensembles"


def run_soft_voting() -> None:
    ENS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split_combined()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    estimators = [
        ("lr", LogisticRegression(max_iter=1000, random_state=42)),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
        ("svm", SVC(probability=True, random_state=42)),
        ("xgb", XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1)),
    ]
    for n, est in estimators:
        assert hasattr(est, "predict_proba"), f"{n} missing predict_proba"

    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline(FEATURE_ORDER)),
            ("classifier", VotingClassifier(estimators=estimators, voting="soft")),
        ]
    )

    cv_res = cross_validate(
        pipe,
        X_train,
        y_train,
        cv=cv,
        scoring={"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"},
        n_jobs=1,
    )
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

    model_path = ENS_DIR / "soft_voting.joblib"
    joblib.dump(pipe, model_path)

    result = {
        "Model": "Soft Voting Ensemble",
        "CV_Acc": round(float(np.mean(cv_res["test_accuracy"])), 4),
        "CV_Prec": round(float(np.mean(cv_res["test_precision"])), 4),
        "CV_Rec": round(float(np.mean(cv_res["test_recall"])), 4),
        "CV_F1": round(float(np.mean(cv_res["test_f1"])), 4),
        "CV_F1_Std": round(float(np.std(cv_res["test_f1"])), 4),
        "CV_ROC_AUC": round(float(np.mean(cv_res["test_roc_auc"])), 4),
        "Test_Acc": round(float(accuracy_score(y_test, y_pred)), 4),
        "Test_Prec": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "Test_Rec": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "Test_F1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "Test_ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
        "Test_PR_AUC": round(float(average_precision_score(y_test, y_prob)), 4),
        "Test_Brier": round(float(brier_score_loss(y_test, y_prob)), 4),
        "confusion_matrix": cm,
        "saved_file": model_path.name,
    }

    print("=" * 88)
    print("COMBINED DIABETES V1 - STEP 7: SOFT VOTING ENSEMBLE")
    print("=" * 88)
    print(pd.DataFrame([{k: v for k, v in result.items() if k not in ("confusion_matrix", "saved_file")}]).to_string(index=False))
    print(f"Confusion Matrix: {cm}")

    with open(REPORTS_DIR / "voting_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    run_soft_voting()
