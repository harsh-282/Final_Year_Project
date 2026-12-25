"""
Shared path, configuration, Windows long-path safety, and evaluation helpers
for CKD Combined V2 (45,400 records).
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
CKD_DIR = EXP_DIR.parent.parent
PROJECT_ROOT = CKD_DIR.parent.parent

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
    s = str(path.resolve())
    if os.name == "nt" and len(s) >= 240 and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


def ensure_dirs() -> None:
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


def clean_string_columns(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Normalize whitespace/tabs/'?' tokens in categorical & target columns and coerce numerics."""
    out = df.copy()
    if "id" in out.columns:
        out = out.drop(columns=["id"])

    for col in cfg["categorical_features"] + [cfg["target_column"]]:
        if col in out.columns:
            out[col] = out[col].apply(
                lambda v: (
                    np.nan
                    if pd.isna(v) or str(v).strip().lower() in {"", "?", "nan", "none"}
                    else str(v).strip().lower()
                )
            )
    for col in cfg["numerical_features"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def get_train_test_split() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    cfg = load_config()
    df = clean_string_columns(load_v2_dataset(), cfg)
    feature_order = cfg["feature_order"]
    target_col = cfg["target_column"]

    X = df[feature_order].copy()
    for col in cfg["categorical_features"]:
        X[col] = X[col].astype(object)
    y = df[target_col].map(cfg["target_mapping"]).astype(int)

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
