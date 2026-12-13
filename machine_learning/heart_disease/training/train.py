"""
Step 6: Individual ML Algorithm Training for Heart Disease (Cleveland).

Trains and evaluates 6 baseline models inside complete leakage-free Pipelines:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. SVM (probability=True)
5. KNN
6. XGBoost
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

HEART_DIR = Path(__file__).resolve().parents[1]
if str(HEART_DIR) not in sys.path:
    sys.path.insert(0, str(HEART_DIR))

from preprocessing.preprocess import (  # noqa: E402
    build_preprocessing_pipeline,
    load_and_split_data,
)

try:
    from xgboost import XGBClassifier

    XGB_OK = True
except ImportError:
    XGB_OK = False


def get_base_models() -> dict:
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }
    if XGB_OK:
        models["XGBoost"] = XGBClassifier(random_state=42, eval_metric="logloss")
    else:
        print("[WARNING] XGBoost not installed. Install with: pip install xgboost")
    return models


def run_individual_training() -> None:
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

    rows = []
    details = []
    print("=" * 90)
    print("HEART DISEASE - STEP 6: INDIVIDUAL BASELINE MODEL TRAINING (5-FOLD STRATIFIED CV)")
    print("=" * 90)

    for name, clf in get_base_models().items():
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

        slug = name.lower().replace(" ", "_")
        model_path = saved_dir / f"heart_{slug}_pipeline.joblib"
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
        details.append({**row, "confusion_matrix": cm, "saved_file": model_path.name})

    comp_df = pd.DataFrame(rows).sort_values(by="Test_ROC_AUC", ascending=False)
    print(comp_df.to_string(index=False))

    comp_df.to_csv(eval_dir / "heart_individual_comparison.csv", index=False)
    with open(eval_dir / "heart_individual_results.json", "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)
    print(f"\nSaved individual models & evaluation reports to {eval_dir}")
    print("=" * 90)


if __name__ == "__main__":
    run_individual_training()
