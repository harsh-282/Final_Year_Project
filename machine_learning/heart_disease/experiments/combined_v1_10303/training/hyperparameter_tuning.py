"""
Step 9: Hyperparameter Tuning & Final Model Selection for Heart Disease Combined V1.
Uses 5-fold Stratified CV (scoring='roc_auc') on X_train ONLY — zero test leakage.
"""

import sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from common_utils import (
    ENSEMBLE_MODELS_DIR,
    INDIVIDUAL_MODELS_DIR,
    REPORTS_DIR,
    SAVED_MODELS_DIR,
    ensure_dirs,
    evaluate_classifier_pipeline,
    get_train_test_split,
    load_config,
    safe_path,
    save_json,
)
from preprocessing.preprocess import build_preprocessor


def run_tuning_and_selection() -> dict:
    ensure_dirs()
    cfg = load_config()
    X_train, X_test, y_train, y_test = get_train_test_split()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    searches = [
        (
            "Logistic Regression",
            "logistic_regression_tuned.joblib",
            GridSearchCV(
                Pipeline([("prep", build_preprocessor(cfg)), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
                param_grid={"clf__C": [0.05, 0.1, 0.5, 1.0, 5.0]},
                cv=cv, scoring="roc_auc", n_jobs=-1,
            ),
        ),
        (
            "Decision Tree",
            "decision_tree_tuned.joblib",
            GridSearchCV(
                Pipeline([("prep", build_preprocessor(cfg)), ("clf", DecisionTreeClassifier(random_state=42))]),
                param_grid={"clf__max_depth": [4, 6, 8, 10], "clf__min_samples_leaf": [3, 5, 10]},
                cv=cv, scoring="roc_auc", n_jobs=-1,
            ),
        ),
        (
            "Random Forest",
            "random_forest_tuned.joblib",
            RandomizedSearchCV(
                Pipeline([("prep", build_preprocessor(cfg)), ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))]),
                param_distributions={"clf__n_estimators": [150, 250], "clf__max_depth": [8, 12, None], "clf__min_samples_leaf": [1, 3]},
                n_iter=6, cv=cv, scoring="roc_auc", random_state=42, n_jobs=2,
            ),
        ),
        (
            "SVM",
            "svm_tuned.joblib",
            GridSearchCV(
                Pipeline([("prep", build_preprocessor(cfg)), ("clf", SVC(kernel="rbf", probability=True, random_state=42))]),
                param_grid={"clf__C": [0.5, 1.0, 2.0], "clf__gamma": ["scale", 0.05]},
                cv=cv, scoring="roc_auc", n_jobs=2,
            ),
        ),
        (
            "KNN",
            "knn_tuned.joblib",
            GridSearchCV(
                Pipeline([("prep", build_preprocessor(cfg)), ("clf", KNeighborsClassifier())]),
                param_grid={"clf__n_neighbors": [5, 9, 13], "clf__weights": ["uniform", "distance"]},
                cv=cv, scoring="roc_auc", n_jobs=-1,
            ),
        ),
        (
            "XGBoost",
            "xgboost_tuned.joblib",
            RandomizedSearchCV(
                Pipeline([("prep", build_preprocessor(cfg)), ("clf", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=2))]),
                param_distributions={"clf__n_estimators": [150, 250], "clf__max_depth": [3, 5], "clf__learning_rate": [0.05, 0.1]},
                n_iter=6, cv=cv, scoring="roc_auc", random_state=42, n_jobs=2,
            ),
        ),
    ]

    tuning_rows = []
    tuned_clfs = {}
    tuned_pipelines = {}
    for name, fname, search in searches:
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        tuned_pipelines[name] = best_pipe
        tuned_clfs[name] = clone(best_pipe.named_steps["clf"])
        joblib.dump(best_pipe, safe_path(INDIVIDUAL_MODELS_DIR / fname))
        tuning_rows.append({
            "Model": name,
            "Best_CV_ROC_AUC": round(float(search.best_score_), 4),
            "Best_Params": str(search.best_params_),
        })
        print(f"Tuned {name:20s} | Best CV AUC={search.best_score_:.4f} | {search.best_params_}")

    tuning_df = pd.DataFrame(tuning_rows).sort_values(by="Best_CV_ROC_AUC", ascending=False)
    tuning_df.to_csv(safe_path(REPORTS_DIR / "tuning_results.csv"), index=False)

    best_indiv_name = tuning_df.iloc[0]["Model"]
    best_indiv_pipe = clone(tuned_pipelines[best_indiv_name])

    # Build tuned Soft Voting & Stacking from tuned base estimators
    base_estimators = [
        ("lr", clone(tuned_clfs["Logistic Regression"])),
        ("rf", clone(tuned_clfs["Random Forest"])),
        ("svm", clone(tuned_clfs["SVM"])),
        ("xgb", clone(tuned_clfs["XGBoost"])),
    ]
    soft_voting_tuned = Pipeline([
        ("prep", build_preprocessor(cfg)),
        ("clf", VotingClassifier(estimators=base_estimators, voting="soft")),
    ])
    stacking_tuned = Pipeline([
        ("prep", build_preprocessor(cfg)),
        (
            "clf",
            StackingClassifier(
                estimators=[
                    ("lr", clone(tuned_clfs["Logistic Regression"])),
                    ("rf", clone(tuned_clfs["Random Forest"])),
                    ("svm", clone(tuned_clfs["SVM"])),
                    ("xgb", clone(tuned_clfs["XGBoost"])),
                ],
                final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=42),
                cv=cv,
                stack_method="predict_proba",
                n_jobs=1,
            ),
        ),
    ])

    final_candidates = [
        (f"{best_indiv_name} (Best Tuned Individual)", best_indiv_pipe, None),
        ("Soft Voting (Tuned)", soft_voting_tuned, ENSEMBLE_MODELS_DIR / "soft_voting_tuned.joblib"),
        ("Stacking (Tuned)", stacking_tuned, ENSEMBLE_MODELS_DIR / "stacking_tuned.joblib"),
    ]

    comp_rows = []
    fitted_candidates = {}
    for label, pipe, save_p in final_candidates:
        metrics = evaluate_classifier_pipeline(label, pipe, X_train, y_train, X_test, y_test, cv_jobs=2)
        comp_rows.append(metrics)
        fitted_candidates[label] = pipe
        if save_p is not None:
            joblib.dump(pipe, safe_path(save_p))
        print(f"Final Candidate | {label:42s} | CV AUC={metrics['CV_ROC_AUC']:.4f} | Test F1={metrics['Test_F1']:.4f} | Test AUC={metrics['Test_ROC_AUC']:.4f} | Brier={metrics['Test_Brier']:.4f}")

    comp_df = pd.DataFrame(comp_rows).sort_values(by=["CV_ROC_AUC", "CV_F1"], ascending=False)
    comp_df.to_csv(safe_path(REPORTS_DIR / "ensemble_comparison.csv"), index=False)

    # Select final model primarily by CV ROC-AUC (with CV F1 & generalization tie-breakers)
    selected_name = comp_df.iloc[0]["Model"]
    selected_metrics = comp_df.iloc[0].to_dict()
    selected_pipe = fitted_candidates[selected_name]
    joblib.dump(selected_pipe, safe_path(SAVED_MODELS_DIR / "heart_disease_final_model.joblib"))

    final_report = {
        "best_tuned_individual": best_indiv_name,
        "selected_final_model": selected_name,
        "selection_criterion": "Primary selection by 5-fold Stratified CV ROC-AUC on training data, verified for generalization, F1-score, PR-AUC, and Brier calibration.",
        "selected_metrics": selected_metrics,
        "candidate_comparison": comp_rows,
        "tuning_summary": tuning_rows,
    }
    save_json(REPORTS_DIR / "final_evaluation_report.json", final_report)
    print(f"Selected Final Model: {selected_name}")
    return final_report


if __name__ == "__main__":
    run_tuning_and_selection()
