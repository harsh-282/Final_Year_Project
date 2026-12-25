"""
Step 9 (Part A): Hyperparameter Tuning on Training CV Only
for Diabetes Combined Dataset (Version 1).

Tunes all 6 individual algorithms using StratifiedKFold(5) and scoring='roc_auc'
strictly on X_train (8,614 rows), then builds Tuned Soft Voting and Tuned Stacking.
"""

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from preprocessing.handle_missing_values import FEATURE_ORDER, REPORTS_DIR  # noqa: E402
from preprocessing.preprocess import (  # noqa: E402
    build_preprocessing_pipeline,
    load_and_split_combined,
)

SAVED_DIR = EXP_DIR / "saved_models"


def run_hyperparameter_tuning() -> None:
    SAVED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, _, y_train, _ = load_and_split_combined()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    specs = [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000, random_state=42),
            {"classifier__C": [0.05, 0.1, 0.5, 1.0, 2.0]},
            False,
        ),
        (
            "Decision Tree",
            DecisionTreeClassifier(random_state=42),
            {"classifier__max_depth": [4, 6, 8, 10], "classifier__min_samples_split": [5, 15, 30]},
            False,
        ),
        (
            "Random Forest",
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "classifier__n_estimators": [150, 250],
                "classifier__max_depth": [6, 8, 10, None],
                "classifier__min_samples_split": [5, 10, 20],
            },
            True,
        ),
        (
            "SVM",
            SVC(probability=True, random_state=42),
            {"classifier__C": [0.5, 1.0, 2.0], "classifier__kernel": ["rbf"]},
            False,
        ),
        (
            "KNN",
            KNeighborsClassifier(n_jobs=-1),
            {"classifier__n_neighbors": [9, 15, 21, 31], "classifier__weights": ["uniform", "distance"]},
            False,
        ),
        (
            "XGBoost",
            XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 4, 5],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
                "classifier__subsample": [0.8, 1.0],
            },
            True,
        ),
    ]

    tuning_rows = []
    tuned_clfs = {}
    tuned_pipes = {}

    print("=" * 88)
    print("COMBINED DIABETES V1 - STEP 9A: HYPERPARAMETER TUNING (CV ROC-AUC)")
    print("=" * 88)

    for name, clf, grid, is_random in specs:
        pipe = Pipeline([("preprocessor", build_preprocessing_pipeline(FEATURE_ORDER)), ("classifier", clf)])
        if is_random:
            search = RandomizedSearchCV(
                pipe, param_distributions=grid, n_iter=8, scoring="roc_auc",
                cv=cv, random_state=42, n_jobs=1, refit=True,
            )
        else:
            search = GridSearchCV(
                pipe, param_grid=grid, scoring="roc_auc", cv=cv, n_jobs=1, refit=True
            )
        search.fit(X_train, y_train)
        best_params = {k.replace("classifier__", ""): v for k, v in search.best_params_.items()}
        tuned_clfs[name] = clone(search.best_estimator_.named_steps["classifier"])
        tuned_pipes[name] = search.best_estimator_

        tuning_rows.append(
            {
                "Model": name,
                "Search_Type": "RandomizedSearchCV" if is_random else "GridSearchCV",
                "Best_CV_ROC_AUC": round(float(search.best_score_), 4),
                "Best_Params": json.dumps(best_params),
            }
        )
        print(f"  {name:<20} -> Best CV ROC-AUC: {search.best_score_:.4f} | {best_params}")

    # Save tuned individual winner + tuned ensembles
    best_ind_name = max(tuning_rows, key=lambda r: r["Best_CV_ROC_AUC"])["Model"]
    joblib.dump(tuned_pipes[best_ind_name], SAVED_DIR / "tuned_best_ind.joblib")

    voting_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline(FEATURE_ORDER)),
            (
                "classifier",
                VotingClassifier(
                    estimators=[
                        ("lr", clone(tuned_clfs["Logistic Regression"])),
                        ("rf", clone(tuned_clfs["Random Forest"])),
                        ("svm", clone(tuned_clfs["SVM"])),
                        ("xgb", clone(tuned_clfs["XGBoost"])),
                    ],
                    voting="soft",
                ),
            ),
        ]
    )
    voting_pipe.fit(X_train, y_train)
    joblib.dump(voting_pipe, SAVED_DIR / "tuned_voting.joblib")

    stacking_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline(FEATURE_ORDER)),
            (
                "classifier",
                StackingClassifier(
                    estimators=[
                        ("lr", clone(tuned_clfs["Logistic Regression"])),
                        ("rf", clone(tuned_clfs["Random Forest"])),
                        ("svm", clone(tuned_clfs["SVM"])),
                        ("xgb", clone(tuned_clfs["XGBoost"])),
                    ],
                    final_estimator=LogisticRegression(max_iter=1000, random_state=42),
                    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                    stack_method="predict_proba",
                    passthrough=False,
                    n_jobs=1,
                ),
            ),
        ]
    )
    stacking_pipe.fit(X_train, y_train)
    joblib.dump(stacking_pipe, SAVED_DIR / "tuned_stacking.joblib")

    pd.DataFrame(tuning_rows).to_csv(REPORTS_DIR / "tuning_results.csv", index=False)
    with open(REPORTS_DIR / "tuning_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_tuned_individual_model": best_ind_name,
                "tuning_results": tuning_rows,
            },
            f,
            indent=2,
        )
    print(f"\nBest tuned individual model: {best_ind_name}")
    print("=" * 88)


if __name__ == "__main__":
    run_hyperparameter_tuning()
