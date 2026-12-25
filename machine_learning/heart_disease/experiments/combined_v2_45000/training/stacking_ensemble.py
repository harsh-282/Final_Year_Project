"""
Step 8: Stacking Ensemble for Heart Disease Combined V2 (45,303 records).
"""

import sys
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import (
    ENSEMBLE_MODELS_DIR,
    REPORTS_DIR,
    ensure_dirs,
    evaluate_classifier_pipeline,
    get_train_test_split,
    load_config,
    safe_path,
    save_json,
)
from preprocessing.preprocess import build_preprocessor
from training.train import make_cpu_rbf_svm


def build_stacking_pipeline(cfg: dict) -> Pipeline:
    stacking = StackingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=200, max_depth=14, random_state=42, n_jobs=-1)),
            ("svm", make_cpu_rbf_svm(C=1.0, gamma=0.05)),
            ("xgb", XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.08, eval_metric="logloss", random_state=42, n_jobs=2)),
        ],
        final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        stack_method="predict_proba",
        n_jobs=1,
    )
    return Pipeline([("prep", build_preprocessor(cfg)), ("clf", stacking)])


def run_stacking() -> dict:
    ensure_dirs()
    cfg = load_config()
    X_train, X_test, y_train, y_test = get_train_test_split()

    pipe = build_stacking_pipeline(cfg)
    metrics = evaluate_classifier_pipeline("Stacking Ensemble", pipe, X_train, y_train, X_test, y_test, cv_jobs=2)
    joblib.dump(pipe, safe_path(ENSEMBLE_MODELS_DIR / "stacking.joblib"))
    save_json(REPORTS_DIR / "stacking_results.json", metrics)
    print(f"Stacking    | CV AUC={metrics['CV_ROC_AUC']:.4f} | Test F1={metrics['Test_F1']:.4f} | Test AUC={metrics['Test_ROC_AUC']:.4f}")
    return metrics


if __name__ == "__main__":
    run_stacking()
