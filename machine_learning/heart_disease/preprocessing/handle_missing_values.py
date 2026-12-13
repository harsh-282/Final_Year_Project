"""
Step 3: Missing-Value Inspection & Imputation Strategy for Heart Disease (Cleveland).

Reports missing values before and after fitting imputers strictly on the
80% training split (zero data leakage). Does not modify the original CSV.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

HEART_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = HEART_DIR / "dataset" / "heart_disease_cleveland.csv"
TARGET_COLUMN = "target"

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak"]
ORDINAL_BINARY_FEATURES = ["sex", "fbs", "exang", "ca"]
NOMINAL_FEATURES = ["cp", "restecg", "slope", "thal"]


def inspect_and_demonstrate_imputation() -> None:
    df = pd.read_csv(DATASET_PATH)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("=" * 80)
    print("HEART DISEASE - STEP 3: MISSING-VALUE HANDLING (TRAIN-ONLY FIT)")
    print("=" * 80)

    miss_df = pd.DataFrame(
        {
            "Total_Missing": X.isnull().sum(),
            "Missing_Pct (%)": (X.isnull().mean() * 100).round(2),
            "Train_Missing": X_train.isnull().sum(),
            "Test_Missing": X_test.isnull().sum(),
        }
    )
    print(miss_df[miss_df["Total_Missing"] > 0])
    print("\nImputation Strategy:")
    print(f"  - Numeric ({NUMERIC_FEATURES}): SimpleImputer(strategy='median')")
    print(f"  - Binary/Ordinal ({ORDINAL_BINARY_FEATURES}): SimpleImputer(strategy='most_frequent')")
    print(f"  - Nominal ({NOMINAL_FEATURES}): SimpleImputer(strategy='most_frequent')")

    num_imp = SimpleImputer(strategy="median").fit(X_train[NUMERIC_FEATURES])
    cat_cols = ORDINAL_BINARY_FEATURES + NOMINAL_FEATURES
    cat_imp = SimpleImputer(strategy="most_frequent").fit(X_train[cat_cols])

    tr_after = int(np.isnan(num_imp.transform(X_train[NUMERIC_FEATURES])).sum()) + int(
        np.isnan(cat_imp.transform(X_train[cat_cols])).sum()
    )
    te_after = int(np.isnan(num_imp.transform(X_test[NUMERIC_FEATURES])).sum()) + int(
        np.isnan(cat_imp.transform(X_test[cat_cols])).sum()
    )

    print(f"\nMissing values remaining AFTER train-only imputation -> Train: {tr_after}, Test: {te_after}")
    print(f"Learned training-set mode for 'ca'   : {cat_imp.statistics_[cat_cols.index('ca')]}")
    print(f"Learned training-set mode for 'thal' : {cat_imp.statistics_[cat_cols.index('thal')]}")
    print("=" * 80)


if __name__ == "__main__":
    try:
        inspect_and_demonstrate_imputation()
    except Exception as exc:
        print(f"[ERROR] Missing-value check failed: {exc}", file=sys.stderr)
        sys.exit(1)
