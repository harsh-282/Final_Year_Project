"""
Imputation Comparison (Median + Most Frequent vs. KNNImputer k=5)
on a stratified 8,000-row training subsample using 5-fold CV.
"""

import sys
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import REPORTS_DIR, ensure_dirs, get_train_test_split, load_config, safe_path, save_json
from preprocessing.preprocess import build_preprocessor


def build_knn_preprocessor(cfg: dict) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", KNNImputer(n_neighbors=5, weights="distance")), ("scaler", StandardScaler())]), cfg["numerical_features"]),
            ("ord_bin", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("scaler", StandardScaler())]), cfg["ordinal_binary_features"]),
            ("nom", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cfg["nominal_features"]),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def run_imputation_comparison() -> list[dict]:
    ensure_dirs()
    cfg = load_config()
    X_train, _, y_train, _ = get_train_test_split()
    X_sub, _, y_sub, _ = train_test_split(X_train, y_train, train_size=8000, stratify=y_train, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    strategies = {
        "SimpleImputer (median + most_frequent)": build_preprocessor(cfg),
        "KNNImputer (k=5, dist) + most_frequent": build_knn_preprocessor(cfg),
    }
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1),
    }

    rows = []
    for strat_name, prep in strategies.items():
        for model_name, clf in models.items():
            pipe = Pipeline([("prep", prep), ("clf", clf)])
            res = cross_validate(pipe, X_sub, y_sub, cv=cv, scoring={"acc": "accuracy", "f1": "f1", "roc_auc": "roc_auc"}, n_jobs=2)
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
