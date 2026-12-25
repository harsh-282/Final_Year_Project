"""
Step 7: Soft Voting Ensemble for Heart Disease Combined V1 (10,303 records).
Combines Logistic Regression, Random Forest, SVM (probability=True), and XGBoost.
"""

import sys
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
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


def build_soft_voting_pipeline(cfg: dict) -> Pipeline:
    voting = VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
            ("rf", RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)),
            ("svm", SVC(C=1.0, kernel="rbf", probability=True, random_state=42)),
            ("xgb", XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, eval_metric="logloss", random_state=42, n_jobs=2)),
        ],
        voting="soft",
    )
    return Pipeline([("prep", build_preprocessor(cfg)), ("clf", voting)])


def run_soft_voting() -> dict:
    ensure_dirs()
    cfg = load_config()
    X_train, X_test, y_train, y_test = get_train_test_split()

    pipe = build_soft_voting_pipeline(cfg)
    metrics = evaluate_classifier_pipeline("Soft Voting Ensemble", pipe, X_train, y_train, X_test, y_test, cv_jobs=2)
    joblib.dump(pipe, safe_path(ENSEMBLE_MODELS_DIR / "soft_voting.joblib"))
    save_json(REPORTS_DIR / "soft_voting_results.json", metrics)
    print(f"Soft Voting | CV AUC={metrics['CV_ROC_AUC']:.4f} | Test F1={metrics['Test_F1']:.4f} | Test AUC={metrics['Test_ROC_AUC']:.4f}")
    return metrics


if __name__ == "__main__":
    run_soft_voting()

