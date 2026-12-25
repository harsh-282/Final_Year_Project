"""
Shared path, configuration, and stratified split helpers for
Heart Disease Combined Dataset Experiment — Version 1 (10,303 records).
"""

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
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
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split


EXP_DIR = Path(__file__).resolve().parent
HEART_DIR = EXP_DIR.parent.parent
PROJECT_ROOT = HEART_DIR.parent.parent

CONFIG_PATH = EXP_DIR / "experiment_config.json"
REPORTS_DIR = EXP_DIR / "reports"
PLOTS_DIR = EXP_DIR / "evaluation" / "plots"
XAI_PLOTS_DIR = EXP_DIR / "explainability" / "plots"
SAVED_MODELS_DIR = EXP_DIR / "saved_models"
INDIVIDUAL_MODELS_DIR = SAVED_MODELS_DIR / "individual"
ENSEMBLE_MODELS_DIR = SAVED_MODELS_DIR / "ensembles"


def ensure_dirs() -> None:
    """Create all required output directories inside combined_v1_10303."""
    for d in [
        REPORTS_DIR,
        PLOTS_DIR,
        XAI_PLOTS_DIR,
        SAVED_MODELS_DIR,
        INDIVIDUAL_MODELS_DIR,
        ENSEMBLE_MODELS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def load_config() -> dict[str, Any]:
    """Load experiment_config.json."""
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_combined_dataset() -> pd.DataFrame:
    """Load the read-only 10,303-record combined Heart Disease CSV."""
    cfg = load_config()
    csv_path = PROJECT_ROOT / cfg["dataset_relative_path"]
    if not csv_path.exists():
        raise FileNotFoundError(f"Combined dataset not found: {csv_path}")
    return pd.read_csv(csv_path)


def get_train_test_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Reproduce the exact stratified 80/20 train-test split (random_state=42)
    with the 13 features in exact schema order.
    """
    cfg = load_config()
    df = load_combined_dataset()
    feature_order = cfg["feature_order"]
    target_col = cfg["target_column"]

    X = df[feature_order].copy()
    y = df[target_col].astype(int).copy()

    return train_test_split(
        X,
        y,
        test_size=float(cfg["split"]["test_size"]),
        random_state=int(cfg["split"]["random_state"]),
        stratify=y,
    )


def safe_path(path: Path) -> str:
    """Return a Windows long-path-safe string if path length approaches MAX_PATH."""
    s = str(path.resolve())
    if os.name == "nt" and len(s) >= 240 and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def save_json(path: Path, data: Any) -> None:
    """Save JSON with UTF-8 encoding and clean indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(safe_path(path), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def evaluate_classifier_pipeline(
    name: str,
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_splits: int = 5,
    cv_jobs: int = -1,
) -> dict[str, Any]:
    """
    Evaluate a complete scikit-learn Pipeline using 5-fold Stratified CV on
    X_train/y_train ONLY, then fit on X_train and evaluate on untouched X_test.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_res = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={"acc": "accuracy", "f1": "f1", "roc_auc": "roc_auc"},
        n_jobs=cv_jobs,
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    return {
        "Model": name,
        "CV_Acc": round(float(cv_res["test_acc"].mean()), 4),
        "CV_Acc_Std": round(float(cv_res["test_acc"].std()), 4),
        "CV_F1": round(float(cv_res["test_f1"].mean()), 4),
        "CV_F1_Std": round(float(cv_res["test_f1"].std()), 4),
        "CV_ROC_AUC": round(float(cv_res["test_roc_auc"].mean()), 4),
        "CV_ROC_AUC_Std": round(float(cv_res["test_roc_auc"].std()), 4),
        "Test_Acc": round(float(accuracy_score(y_test, y_pred)), 4),
        "Test_Prec": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "Test_Rec": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "Test_F1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "Test_ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
        "Test_PR_AUC": round(float(average_precision_score(y_test, y_prob)), 4),
        "Test_Brier": round(float(brier_score_loss(y_test, y_prob)), 4),
        "Confusion_Matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
