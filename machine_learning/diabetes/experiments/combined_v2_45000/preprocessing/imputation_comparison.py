"""
Imputation Comparison (SimpleImputer(median) vs. KNNImputer(k=5))
on Training Data ONLY using 5-fold Stratified CV.
"""

import sys
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import REPORTS_DIR, ensure_dirs, get_train_test_split, safe_path, save_json


def run_imputation_comparison() -> list[dict]:
    ensure_dirs()
    X_train, _, y_train, _ = get_train_test_split()
    # Use a stratified 8,000-row training subsample for CPU-feasible O(n^2) KNNImputer comparison
    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train, train_size=8000, stratify=y_train, random_state=42
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    strategies = {
        "Median Imputation": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
        "KNN Imputation (k=5)": Pipeline([("imp", KNNImputer(n_neighbors=5, weights="distance")), ("sc", StandardScaler())]),
    }
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1),
    }

    rows = []
    for strat_name, prep in strategies.items():
        for model_name, clf in models.items():
            pipe = Pipeline([("prep", prep), ("clf", clf)])
            res = cross_validate(
                pipe, X_sub, y_sub, cv=cv,
                scoring={"acc": "accuracy", "f1": "f1", "roc_auc": "roc_auc"},
                n_jobs=2,
            )
            rows.append({
                "imputation_strategy": strat_name,
                "model": model_name,
                "cv_accuracy": round(float(res["test_acc"].mean()), 4),
                "cv_f1": round(float(res["test_f1"].mean()), 4),
                "cv_roc_auc": round(float(res["test_roc_auc"].mean()), 4),
            })

    df_res = pd.DataFrame(rows)
    df_res.to_csv(safe_path(REPORTS_DIR / "imputation_comparison.csv"), index=False)
    save_json(REPORTS_DIR / "imputation_comparison.json", {"results": rows})
    print("Imputation comparison complete:\n", df_res.to_string(index=False))
    return rows


if __name__ == "__main__":
    run_imputation_comparison()
