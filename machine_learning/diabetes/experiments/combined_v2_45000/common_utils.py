"""
Shared path, configuration, Windows long-path safety, and evaluation helpers
for Diabetes Combined V2 (45,768 records).
"""

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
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
DIABETES_DIR = EXP_DIR.parent.parent
PROJECT_ROOT = DIABETES_DIR.parent.parent

CONFIG_PATH = EXP_DIR / "experiment_config.json"
REPORTS_DIR = EXP_DIR / "reports"
PLOTS_DIR = EXP_DIR / "evaluation" / "plots"
XAI_DIR = EXP_DIR / "explainability"
XAI_PLOTS_DIR = XAI_DIR / "plots"
SAVED_MODELS_DIR = EXP_DIR / "saved_models"
INDIVIDUAL_MODELS_DIR = SAVED_MODELS_DIR / "individual"
ENSEMBLE_MODELS_DIR = SAVED_MODELS_DIR / "ensembles"
AUDIT_DIR = EXP_DIR / "audit"


def safe_path(path: Path) -> str:
    """Return a Windows long-path-safe string when path length approaches MAX_PATH."""
    s = str(path.resolve())
    if os.name == "nt" and len(s) >= 240 and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def ensure_dirs() -> None:
    """Create all required output directories inside combined_v2_45000."""
    for d in [
        EXP_DIR / "dataset",
        REPORTS_DIR,
        PLOTS_DIR,
        XAI_PLOTS_DIR,
        SAVED_MODELS_DIR,
        INDIVIDUAL_MODELS_DIR,
        ENSEMBLE_MODELS_DIR,
        AUDIT_DIR,
    ]:
        Path(safe_path(d)).mkdir(parents=True, exist_ok=True)


def load_config() -> dict[str, Any]:
    with open(safe_path(CONFIG_PATH), "r", encoding="utf-8") as f:
        return json.load(f)


def load_v2_dataset() -> pd.DataFrame:
    cfg = load_config()
    csv_path = PROJECT_ROOT / cfg["dataset_relative_path"]
    if not csv_path.exists():
        raise FileNotFoundError(f"Combined V2 dataset not found: {csv_path}")
    return pd.read_csv(safe_path(csv_path))


def replace_biological_zeros(df: pd.DataFrame, zero_cols: list[str]) -> pd.DataFrame:
    """Convert 0 to np.nan only in unrecorded physiological columns."""
    out = df.copy()
    for col in zero_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out.loc[out[col] == 0, col] = np.nan
    return out


def get_train_test_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Reproduce the exact stratified 80/20 train-test split (random_state=42)
    with the 8 features in exact schema order and biological zeros set to NaN.
    """
    cfg = load_config()
    df = load_v2_dataset()
    feature_order = cfg["feature_order"]
    target_col = cfg["target_column"]

    X = replace_biological_zeros(df[feature_order], cfg["zero_as_missing_columns"])
    y = df[target_col].astype(int).copy()

    return train_test_split(
        X,
        y,
        test_size=float(cfg["split"]["test_size"]),
        random_state=int(cfg["split"]["random_state"]),
        stratify=y,
    )


def save_json(path: Path, data: Any) -> None:
    Path(safe_path(path.parent)).mkdir(parents=True, exist_ok=True)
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
    cv_jobs: int = 2,
) -> dict[str, Any]:
    """
    Evaluate a complete Pipeline using 5-fold Stratified CV on X_train/y_train ONLY,
    then fit on X_train and evaluate once on untouched X_test.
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
