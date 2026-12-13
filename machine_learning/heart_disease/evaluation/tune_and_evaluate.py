"""
Step 8: Hyperparameter Tuning (ROC-AUC on Training CV Only) & Full 8-Model Evaluation
for Heart Disease (Cleveland).

Compares all 6 tuned individual models + tuned Soft Voting + tuned Stacking
on the exact same untouched held-out test set (61 rows, random_state=42).
Selects the best model objectively based on actual CV ROC-AUC + test metrics.
"""

import json
from pathlib import Path
import sys
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

HEART_DIR = Path(__file__).resolve().parents[1]
if str(HEART_DIR) not in sys.path:
    sys.path.insert(0, str(HEART_DIR))

from preprocessing.preprocess import (  # noqa: E402
    build_preprocessing_pipeline,
    load_and_split_data,
)

CLASS_NAMES = ["No Heart Disease (0)", "Heart Disease (1)"]


def run_tuning_and_evaluation() -> None:
    saved_dir = HEART_DIR / "saved_models"
    eval_dir = HEART_DIR / "evaluation"
    saved_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = load_and_split_data()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    param_specs = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {"classifier__C": [0.1, 0.5, 1.0, 2.0, 5.0]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=42),
            {
                "classifier__max_depth": [3, 4, 5, 7, None],
                "classifier__min_samples_split": [2, 5, 10],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [4, 6, None],
                "classifier__min_samples_split": [2, 5],
            },
        ),
        "SVM": (
            SVC(probability=True, random_state=42),
            {
                "classifier__C": [0.1, 0.5, 1.0, 2.0],
                "classifier__kernel": ["rbf", "linear"],
            },
        ),
        "KNN": (
            KNeighborsClassifier(),
            {
                "classifier__n_neighbors": [5, 7, 9, 11, 15],
                "classifier__weights": ["uniform", "distance"],
            },
        ),
        "XGBoost": (
            XGBClassifier(random_state=42, eval_metric="logloss"),
            {
                "classifier__n_estimators": [50, 100],
                "classifier__max_depth": [2, 3, 4],
                "classifier__learning_rate": [0.03, 0.05, 0.1],
            },
        ),
    }

    tuned_classifiers = {}
    tuned_best_params = {}
    fitted_pipelines = {}

    print("=" * 92)
    print("HEART DISEASE - STEP 8: HYPERPARAMETER TUNING (PRIMARY METRIC: TRAINING CV ROC-AUC)")
    print("=" * 92)

    for name, (clf, grid) in param_specs.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessing_pipeline()),
                ("classifier", clf),
            ]
        )
        search = GridSearchCV(
            pipe, param_grid=grid, scoring="roc_auc", cv=cv, n_jobs=1, refit=True
        )
        search.fit(X_train, y_train)
        tuned_best_params[name] = {
            k.replace("classifier__", ""): v for k, v in search.best_params_.items()
        }
        tuned_classifiers[name] = clone(search.best_estimator_.named_steps["classifier"])
        fitted_pipelines[name] = search.best_estimator_
        print(f"  {name:<20} -> Best CV ROC-AUC: {search.best_score_:.4f} | Params: {tuned_best_params[name]}")

    # Build Tuned Soft Voting & Tuned Stacking using tuned base estimators
    base_list = [
        ("lr", clone(tuned_classifiers["Logistic Regression"])),
        ("rf", clone(tuned_classifiers["Random Forest"])),
        ("svm", clone(tuned_classifiers["SVM"])),
        ("xgb", clone(tuned_classifiers["XGBoost"])),
    ]

    voting_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline()),
            ("classifier", VotingClassifier(estimators=base_list, voting="soft")),
        ]
    )
    voting_pipe.fit(X_train, y_train)
    fitted_pipelines["Soft Voting (Tuned)"] = voting_pipe
    tuned_best_params["Soft Voting (Tuned)"] = {"estimators": ["lr", "rf", "svm", "xgb"], "voting": "soft"}

    stacking_pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessing_pipeline()),
            (
                "classifier",
                StackingClassifier(
                    estimators=[
                        ("lr", clone(tuned_classifiers["Logistic Regression"])),
                        ("rf", clone(tuned_classifiers["Random Forest"])),
                        ("svm", clone(tuned_classifiers["SVM"])),
                        ("xgb", clone(tuned_classifiers["XGBoost"])),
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
    fitted_pipelines["Stacking (Tuned)"] = stacking_pipe
    tuned_best_params["Stacking (Tuned)"] = {
        "estimators": ["lr", "rf", "svm", "xgb"],
        "meta_learner": "LogisticRegression",
    }

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows = []
    details = {}
    plot_cache = {}

    for name, pipe in fitted_pipelines.items():
        cv_res = cross_validate(clone(pipe), X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        cls_dict = classification_report(
            y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
        )

        row = {
            "Model": name,
            "CV_Acc": round(float(np.mean(cv_res["test_accuracy"])), 4),
            "CV_F1": round(float(np.mean(cv_res["test_f1"])), 4),
            "CV_ROC_AUC": round(float(np.mean(cv_res["test_roc_auc"])), 4),
            "Test_Acc": round(float(accuracy_score(y_test, y_pred)), 4),
            "Test_Prec": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "Test_Rec": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "Test_F1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "Test_ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            "Test_PR_AUC": round(float(average_precision_score(y_test, y_prob)), 4),
            "Test_Brier": round(float(brier_score_loss(y_test, y_prob)), 4),
        }
        rows.append(row)
        details[name] = {
            "best_params": tuned_best_params[name],
            "metrics": row,
            "confusion_matrix": cm.tolist(),
            "classification_report": cls_dict,
        }
        plot_cache[name] = {"y_prob": y_prob, "cm": cm, "row": row}

    comp_df = pd.DataFrame(rows).sort_values(by=["CV_ROC_AUC", "Test_F1"], ascending=False)
    print("\n" + "=" * 92)
    print("ALL 8 TUNED MODELS — TRAINING CV & HELD-OUT TEST COMPARISON (SORTED BY CV ROC-AUC)")
    print("=" * 92)
    print(comp_df.to_string(index=False))

    # Select best model strictly by Training CV ROC-AUC (zero test-set selection leakage!)
    best_model_name = str(comp_df.iloc[0]["Model"])
    print(f"\nSelected Best Model (by Training CV ROC-AUC, no test leakage): {best_model_name}")

    # Save selected tuned model for Step 9 & Step 10
    selected_path = saved_dir / "heart_selected_tuned_pipeline.joblib"
    joblib.dump(fitted_pipelines[best_model_name], selected_path)

    # Also persist tuned Soft Voting & Stacking pipelines for reference
    joblib.dump(fitted_pipelines["Soft Voting (Tuned)"], saved_dir / "heart_soft_voting_tuned.joblib")
    joblib.dump(fitted_pipelines["Stacking (Tuned)"], saved_dir / "heart_stacking_tuned.joblib")

    comp_df.to_csv(eval_dir / "heart_final_comparison.csv", index=False)
    with open(eval_dir / "heart_final_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_model_by_cv_roc_auc": best_model_name,
                "split": {"train": int(len(X_train)), "test": int(len(X_test)), "random_state": 42},
                "models": details,
            },
            f,
            indent=2,
        )

    # ROC Curves
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name, info in plot_cache.items():
        fpr, tpr, _ = roc_curve(y_test, info["y_prob"], pos_label=1)
        ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC={info['row']['Test_ROC_AUC']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1)
    ax.set_title("Heart Disease — ROC Curves (All 8 Tuned Models, Test Set)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(eval_dir / "heart_roc_curves.png", dpi=150)
    plt.close(fig)

    # PR Curves
    prevalence = float(np.mean(y_test == 1))
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for name, info in plot_cache.items():
        prec, rec, _ = precision_recall_curve(y_test, info["y_prob"], pos_label=1)
        ax.plot(rec, prec, lw=1.8, label=f"{name} (AP={info['row']['Test_PR_AUC']:.3f})")
    ax.axhline(prevalence, linestyle="--", color="gray", lw=1, label=f"Prevalence ({prevalence:.3f})")
    ax.set_title("Heart Disease — Precision-Recall Curves (All 8 Tuned Models)")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(eval_dir / "heart_pr_curves.png", dpi=150)
    plt.close(fig)

    # Bar chart comparison (CV ROC-AUC vs Test ROC-AUC vs Test F1)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(comp_df))
    w = 0.25
    ax.bar(x - w, comp_df["CV_ROC_AUC"], width=w, label="CV ROC-AUC", color="#0f766e")
    ax.bar(x, comp_df["Test_ROC_AUC"], width=w, label="Test ROC-AUC", color="#0284c7")
    ax.bar(x + w, comp_df["Test_F1"], width=w, label="Test F1", color="#d97706")
    ax.set_xticks(x)
    ax.set_xticklabels(comp_df["Model"], rotation=25, ha="right", fontsize=9)
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Heart Disease — Tuned Model Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(eval_dir / "heart_model_comparison_chart.png", dpi=150)
    plt.close(fig)

    # Top 4 Confusion Matrices (2x2 grid: best model + RF + Soft Voting + Stacking)
    top_names = list(comp_df["Model"].head(4))
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8))
    for ax, name in zip(axes.flatten(), top_names):
        disp = ConfusionMatrixDisplay(
            confusion_matrix=plot_cache[name]["cm"],
            display_labels=["No Disease (0)", "Heart Dis. (1)"],
        )
        disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
        ax.set_title(name, fontsize=10)
    fig.suptitle("Heart Disease — Top 4 Confusion Matrices (Test Set)")
    fig.tight_layout()
    fig.savefig(eval_dir / "heart_confusion_matrices.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved final comparison CSV, JSON, and 4 plots in {eval_dir}")
    print("=" * 92)


if __name__ == "__main__":
    run_tuning_and_evaluation()
