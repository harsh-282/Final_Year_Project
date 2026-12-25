"""
Step 9: Hyperparameter Tuning & Final Model Selection for Diabetes Combined V2 (45,768 records).
Uses Stratified CV (scoring='roc_auc') on X_train ONLY — zero test leakage.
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
    safe_path,
    save_json,
)
from preprocessing.preprocess import build_preprocessor
from training.train import make_cpu_rbf_svm


def run_tuning_and_selection() -> dict:
    ensure_dirs()
    X_train, X_test, y_train, y_test = get_train_test_split()
    tune_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    eval_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    searches = [
        (
            "Logistic Regression",
            "logistic_regression_tuned.joblib",
            GridSearchCV(
                Pipeline([("prep", build_preprocessor("median")), ("clf", LogisticRegression(max_iter=1000, random_state=42))]),
                param_grid={"clf__C": [0.1, 1.0, 5.0], "clf__solver": ["lbfgs", "liblinear"]},
                cv=tune_cv, scoring="roc_auc", n_jobs=2,
            ),
        ),
        (
            "Decision Tree",
            "decision_tree_tuned.joblib",
            GridSearchCV(
                Pipeline([("prep", build_preprocessor("median")), ("clf", DecisionTreeClassifier(random_state=42))]),
                param_grid={"clf__max_depth": [8, 12, 16], "clf__min_samples_leaf": [3, 5]},
                cv=tune_cv, scoring="roc_auc", n_jobs=2,
            ),
        ),
        (
            "Random Forest",
            "random_forest_tuned.joblib",
            RandomizedSearchCV(
                Pipeline([("prep", build_preprocessor("median")), ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))]),
                param_distributions={"clf__n_estimators": [150, 250], "clf__max_depth": [14, 18, None], "clf__min_samples_split": [2, 5]},
                n_iter=4, cv=tune_cv, scoring="roc_auc", random_state=42, n_jobs=2,
            ),
        ),
        (
            "SVM",
            "svm_tuned.joblib",
            GridSearchCV(
                Pipeline([("prep", build_preprocessor("median")), ("clf", make_cpu_rbf_svm())]),
                param_grid={"clf__svc__estimator__C": [1.0, 3.0], "clf__nystroem__gamma": [0.1, 0.25]},
                cv=tune_cv, scoring="roc_auc", n_jobs=2,
            ),
        ),
        (
            "KNN",
            "knn_tuned.joblib",
            GridSearchCV(
                Pipeline([("prep", build_preprocessor("median")), ("clf", KNeighborsClassifier(n_jobs=-1))]),
                param_grid={"clf__n_neighbors": [5, 9, 13], "clf__weights": ["uniform", "distance"]},
                cv=tune_cv, scoring="roc_auc", n_jobs=2,
            ),
        ),
        (
            "XGBoost",
            "xgboost_tuned.joblib",
            RandomizedSearchCV(
                Pipeline([("prep", build_preprocessor("median")), ("clf", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=2))]),
                param_distributions={"clf__n_estimators": [200, 300], "clf__max_depth": [5, 7], "clf__learning_rate": [0.08, 0.12], "clf__subsample": [0.85, 1.0]},
                n_iter=4, cv=tune_cv, scoring="roc_auc", random_state=42, n_jobs=2,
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
            "Best_Tune_CV_ROC_AUC": round(float(search.best_score_), 4),
            "Best_Params": str(search.best_params_),
        })
        print(f"Tuned {name:20s} | Best 3-Fold CV AUC={search.best_score_:.4f} | {search.best_params_}")

    tuning_df = pd.DataFrame(tuning_rows).sort_values(by="Best_Tune_CV_ROC_AUC", ascending=False)
    tuning_df.to_csv(safe_path(REPORTS_DIR / "tuning_results.csv"), index=False)

    # Full 5-fold Stratified CV comparison of Best Tuned Individual vs Tuned Soft Voting vs Tuned Stacking
    best_indiv_name = tuning_df.iloc[0]["Model"]
    best_indiv_pipe = clone(tuned_pipelines[best_indiv_name])

    soft_voting_tuned = Pipeline([
        ("prep", build_preprocessor("median")),
        ("clf", VotingClassifier(
            estimators=[
                ("lr", clone(tuned_clfs["Logistic Regression"])),
                ("rf", clone(tuned_clfs["Random Forest"])),
                ("svm", clone(tuned_clfs["SVM"])),
                ("xgb", clone(tuned_clfs["XGBoost"])),
            ],
            voting="soft",
        )),
    ])
    stacking_tuned = Pipeline([
        ("prep", build_preprocessor("median")),
        ("clf", StackingClassifier(
            estimators=[
                ("lr", clone(tuned_clfs["Logistic Regression"])),
                ("rf", clone(tuned_clfs["Random Forest"])),
                ("svm", clone(tuned_clfs["SVM"])),
                ("xgb", clone(tuned_clfs["XGBoost"])),
            ],
            final_estimator=LogisticRegression(C=1.0, max_iter=1000, random_state=42),
            cv=eval_cv,
            stack_method="predict_proba",
            n_jobs=1,
        )),
    ])

    candidates = [
        (f"{best_indiv_name} (Tuned)", best_indiv_pipe, None),
        ("Soft Voting (Tuned)", soft_voting_tuned, ENSEMBLE_MODELS_DIR / "soft_voting_tuned.joblib"),
        ("Stacking (Tuned)", stacking_tuned, ENSEMBLE_MODELS_DIR / "stacking_tuned.joblib"),
    ]

    comp_rows = []
    fitted = {}
    for label, pipe, save_p in candidates:
        m = evaluate_classifier_pipeline(label, pipe, X_train, y_train, X_test, y_test, n_splits=5, cv_jobs=2)
        comp_rows.append(m)
        fitted[label] = pipe
        if save_p is not None:
            joblib.dump(pipe, safe_path(save_p))
        print(f"Final Candidate | {label:32s} | CV AUC={m['CV_ROC_AUC']:.4f} | CV F1={m['CV_F1']:.4f} | Test F1={m['Test_F1']:.4f} | Test AUC={m['Test_ROC_AUC']:.4f}")

    comp_df = pd.DataFrame(comp_rows).sort_values(
        by=["CV_ROC_AUC", "CV_F1", "CV_Acc"],
        ascending=False,
    )
    comp_df.to_csv(safe_path(REPORTS_DIR / "ensemble_comparison.csv"), index=False)

    selected_name = comp_df.iloc[0]["Model"]
    selected_metrics = comp_df.iloc[0].to_dict()
    joblib.dump(fitted[selected_name], safe_path(SAVED_MODELS_DIR / "diabetes_v2_final_model.joblib"))

    final_report = {
        "best_tuned_individual": best_indiv_name,
        "selected_final_model": selected_name,
        "selection_criterion": "Primary selection by 5-fold Stratified CV ROC-AUC, secondary CV F1-score, tertiary CV Accuracy and stability on training data only.",
        "selected_metrics": selected_metrics,
        "candidate_comparison": comp_rows,
        "tuning_summary": tuning_rows,
    }
    save_json(REPORTS_DIR / "final_evaluation_report.json", final_report)
    print(f"Selected Final Model: {selected_name}")
    return final_report


if __name__ == "__main__":
    run_tuning_and_selection()
