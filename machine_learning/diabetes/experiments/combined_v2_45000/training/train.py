"""
Step 6: Train Six Individual ML Classifiers for Diabetes Combined V2 (45,768 records).
Note: For 36,614 training rows on CPU, RBF-SVM uses Nystroem(kernel='rbf', n_components=300)
+ CalibratedClassifierCV(LinearSVC) to avoid O(n^2) SVC runtime (~389s/fit).
"""

import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import (
    INDIVIDUAL_MODELS_DIR,
    REPORTS_DIR,
    ensure_dirs,
    evaluate_classifier_pipeline,
    get_train_test_split,
    safe_path,
    save_json,
)
from preprocessing.preprocess import build_preprocessor


def make_cpu_rbf_svm(C: float = 1.0, gamma: float = 0.125) -> Pipeline:
    return Pipeline([
        ("nystroem", Nystroem(kernel="rbf", gamma=gamma, n_components=300, random_state=42)),
        ("svc", CalibratedClassifierCV(LinearSVC(C=C, dual=False, max_iter=2000, random_state=42), cv=3)),
    ])


def get_baseline_models() -> dict[str, tuple[str, object]]:
    return {
        "Logistic Regression": ("logistic_regression.joblib", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        "Decision Tree": ("decision_tree.joblib", DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=42)),
        "Random Forest": ("random_forest.joblib", RandomForestClassifier(n_estimators=200, max_depth=16, random_state=42, n_jobs=-1)),
        "SVM": ("svm.joblib", make_cpu_rbf_svm(C=1.0, gamma=0.125)),
        "KNN": ("knn.joblib", KNeighborsClassifier(n_neighbors=9, weights="distance", n_jobs=-1)),
        "XGBoost": ("xgboost.joblib", XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.08, eval_metric="logloss", random_state=42, n_jobs=2)),
    }


def run_individual_training() -> list[dict]:
    ensure_dirs()
    X_train, X_test, y_train, y_test = get_train_test_split()

    results = []
    for name, (fname, clf) in get_baseline_models().items():
        pipe = Pipeline([("prep", build_preprocessor("median")), ("clf", clf)])
        metrics = evaluate_classifier_pipeline(name, pipe, X_train, y_train, X_test, y_test, cv_jobs=2)
        joblib.dump(pipe, safe_path(INDIVIDUAL_MODELS_DIR / fname))
        results.append(metrics)
        print(f"Trained {name:20s} | CV AUC={metrics['CV_ROC_AUC']:.4f} | Test F1={metrics['Test_F1']:.4f} | Test AUC={metrics['Test_ROC_AUC']:.4f}")

    df = pd.DataFrame(results).sort_values(by=["CV_ROC_AUC", "CV_F1"], ascending=False)
    df.to_csv(safe_path(REPORTS_DIR / "model_comparison.csv"), index=False)
    save_json(REPORTS_DIR / "individual_model_results.json", {"models": results})
    return results


if __name__ == "__main__":
    run_individual_training()
