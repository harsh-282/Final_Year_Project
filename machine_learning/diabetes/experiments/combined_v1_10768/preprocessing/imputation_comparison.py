"""
Step 3 (Imputation Comparison): Median vs KNN Imputation (k=5, distance-weighted)
on Diabetes Combined Dataset (Version 1), evaluated via 5-fold Stratified CV
on X_train and held-out test metrics (no data leakage).
"""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from preprocessing.handle_missing_values import FEATURE_ORDER, REPORTS_DIR  # noqa: E402
from preprocessing.preprocess import load_and_split_combined  # noqa: E402


def build_imputer_pipe(strategy: str) -> ColumnTransformer:
    if strategy == "median":
        steps = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    else:
        steps = [
            ("scaler_pre", StandardScaler()),
            ("imputer", KNNImputer(n_neighbors=5, weights="distance")),
            ("scaler_post", StandardScaler()),
        ]
    return ColumnTransformer([("num", Pipeline(steps=steps), FEATURE_ORDER)], remainder="drop")


def run_imputation_comparison() -> None:
    X_train, X_test, y_train, y_test = load_and_split_combined()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    for strat in ("median", "knn"):
        for model_name, clf in (
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=42)),
            ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
        ):
            pipe = Pipeline([("preprocessor", build_imputer_pipe(strat)), ("classifier", clf)])
            cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring={"f1": "f1", "roc_auc": "roc_auc", "acc": "accuracy"}, n_jobs=1)
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_prob = pipe.predict_proba(X_test)[:, 1]
            rows.append(
                {
                    "Imputation": "Median" if strat == "median" else "KNN (k=5)",
                    "Model": model_name,
                    "CV_Acc": round(float(np.mean(cv_res["test_acc"])), 4),
                    "CV_F1": round(float(np.mean(cv_res["test_f1"])), 4),
                    "CV_ROC_AUC": round(float(np.mean(cv_res["test_roc_auc"])), 4),
                    "Test_Acc": round(float(accuracy_score(y_test, y_pred)), 4),
                    "Test_F1": round(float(f1_score(y_test, y_pred)), 4),
                    "Test_ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
                    "Test_Brier": round(float(brier_score_loss(y_test, y_prob)), 4),
                }
            )

    df = pd.DataFrame(rows)
    print("=" * 88)
    print("COMBINED DIABETES V1 - MEDIAN VS KNN IMPUTATION COMPARISON")
    print("=" * 88)
    print(df.to_string(index=False))

    with open(REPORTS_DIR / "imputation_comparison.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    headers = list(df.columns)
    md_lines = [
        "# Imputation Comparison — Combined Diabetes Dataset (Version 1)",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ] + ["| " + " | ".join(str(v) for v in r.values) + " |" for _, r in df.iterrows()]
    with open(REPORTS_DIR / "IMPUTATION_COMPARISON_REPORT.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")


if __name__ == "__main__":
    run_imputation_comparison()
