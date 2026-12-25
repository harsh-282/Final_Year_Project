"""
Imputation Comparison (Baseline Median/Most-Frequent vs. KNNImputer k=5)
using 5-fold Stratified CV on Training Data ONLY (zero test leakage).
"""

import sys
from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import REPORTS_DIR, ensure_dirs, get_train_test_split, load_config, safe_path, save_json
from preprocessing.preprocess import build_preprocessor


def build_knn_preprocessor(cfg: dict) -> ColumnTransformer:
    num_cols = cfg["numerical_features"]
    ord_bin_cols = cfg["ordinal_binary_features"]
    nom_cols = cfg["nominal_features"]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", KNNImputer(n_neighbors=5, weights="distance")), ("scaler", StandardScaler())]), num_cols),
            ("ord_bin", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("scaler", StandardScaler())]), ord_bin_cols),
            ("nom", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), nom_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def run_imputation_comparison() -> list[dict]:
    ensure_dirs()
    cfg = load_config()
    X_train, _, y_train, _ = get_train_test_split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    strategies = {
        "SimpleImputer (median + most_frequent)": build_preprocessor(cfg),
        "KNNImputer (k=5, dist) + most_frequent": build_knn_preprocessor(cfg),
    }
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
    }

    rows = []
    for strat_name, prep in strategies.items():
        for model_name, clf in models.items():
            pipe = Pipeline([("prep", prep), ("clf", clf)])
            res = cross_validate(
                pipe, X_train, y_train, cv=cv,
                scoring={"acc": "accuracy", "f1": "f1", "roc_auc": "roc_auc"},
                n_jobs=-1,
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

