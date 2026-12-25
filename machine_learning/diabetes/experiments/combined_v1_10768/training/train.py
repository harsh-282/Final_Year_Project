"""
Step 6: Individual ML Algorithm Training for Diabetes Combined Dataset (Version 1).
Trains & 5-fold stratified CV validates 6 baseline models inside leakage-free Pipelines.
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
    average_precision_score,
    brier_score_loss,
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
from xgboost import XGBClassifier

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from preprocessing.handle_missing_values import FEATURE_ORDER, REPORTS_DIR  # noqa: E402
from preprocessing.preprocess import (  # noqa: E402
    build_preprocessing_pipeline,
    load_and_split_combined,
)

IND_DIR = EXP_DIR / "saved_models" / "individual"


def run_individual_training() -> None:
    IND_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split_combined()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "SVM": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1),
    }

    rows = []
    details = []
    print("=" * 94)
    print("COMBINED DIABETES V1 - STEP 6: INDIVIDUAL MODEL TRAINING (5-FOLD STRATIFIED CV)")
    print("=" * 94)

    slug_map = {
        "Logistic Regression": "lr",
        "Decision Tree": "dt",
        "Random Forest": "rf",
        "SVM": "svm",
        "KNN": "knn",
        "XGBoost": "xgb",
    }

    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", build_preprocessing_pipeline(FEATURE_ORDER)), ("classifier", clf)])
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        pipe.fit(X_train, y_train)

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

        model_path = IND_DIR / f"{slug_map[name]}.joblib"
        joblib.dump(pipe, model_path)

        row = {
            "Model": name,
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
        }
        rows.append(row)
        details.append({**row, "confusion_matrix": cm, "saved_file": model_path.name})

    comp_df = pd.DataFrame(rows).sort_values(by=["CV_ROC_AUC", "CV_F1"], ascending=False)
    print(comp_df.to_string(index=False))

    comp_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    with open(REPORTS_DIR / "individual_results.json", "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)
    print(f"\nSaved individual models to {IND_DIR}")
    print("=" * 94)


if __name__ == "__main__":
    run_individual_training()
