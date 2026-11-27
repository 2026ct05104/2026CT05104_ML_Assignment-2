"""
Adult Income Classification - Assignment 2
Downloads the UCI Adult dataset, preprocesses it without leakage,
trains five classifiers, evaluates six metrics, and saves outputs.
"""
from pathlib import Path
import urllib.request
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_score,
                             recall_score, f1_score, matthews_corrcoef)
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num",
    "marital_status", "occupation", "relationship", "race", "sex",
    "capital_gain", "capital_loss", "hours_per_week", "native_country",
    "income"
]
TRAIN_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
TEST_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"

def download_adult():
    """Download original UCI train/test files and combine them for one stratified split."""
    train_path = DATA_DIR / "adult.data"
    test_path = DATA_DIR / "adult.test"
    for url, path in [(TRAIN_URL, train_path), (TEST_URL, test_path)]:
        if not path.exists():
            print(f"Downloading {url}")
            urllib.request.urlretrieve(url, path)
    train = pd.read_csv(train_path, names=COLUMNS, na_values="?", skipinitialspace=True)
    test = pd.read_csv(test_path, names=COLUMNS, na_values="?", skipinitialspace=True,
                       skiprows=1, comment="|")
    df = pd.concat([train, test], ignore_index=True)
    df["income"] = df["income"].astype(str).str.strip().str.rstrip(".")
    df = df[df["income"].isin(["<=50K", ">50K"])].copy()
    return df

def main():
    df = download_adult()
    print("Dataset shape before cleaning:", df.shape)
    print("Missing values by column:\n", df.isna().sum())
    print("Duplicate rows:", int(df.duplicated().sum()))
    df = df.drop_duplicates().reset_index(drop=True)
    print("Shape after duplicate removal:", df.shape)
    print("Class distribution:\n", df["income"].value_counts())
    print("Class proportions:\n", df["income"].value_counts(normalize=True).round(4))

    X = df.drop(columns="income")
    y = (df["income"] == ">50K").astype(int)
    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    numerical = X.select_dtypes(exclude=["object"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numerical),
        ("categorical", categorical_pipe, categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1500, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=12, min_samples_leaf=5,
                                                class_weight="balanced", random_state=SEED),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=7, weights="distance"),
        "Gaussian Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=250, max_depth=18,
                                                min_samples_leaf=3, n_jobs=-1,
                                                class_weight="balanced_subsample",
                                                random_state=SEED)
    }
    rows, fitted = [], {}
    for name, estimator in models.items():
        # GaussianNB requires dense input; other models can use the same dense representation.
        pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        probability = pipe.predict_proba(X_test)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "AUC": roc_auc_score(y_test, probability),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "MCC": matthews_corrcoef(y_test, pred)
        })
        fitted[name] = pipe
        print(f"Completed: {name}")

    results = pd.DataFrame(rows).sort_values("F1", ascending=False)
    results.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    # Save the exact held-out rows and labels used for evaluation.
    test_export = X_test.copy()
    test_export["actual_income_gt50k"] = y_test
    test_export.to_csv(ROOT / "test_data.csv", index=False)

    ax = results.set_index("Model")[["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]].plot(
        kind="bar", figsize=(14, 7), ylim=(-1, 1), rot=20
    )
    ax.set_title("Adult Income Classification - Model Metric Comparison")
    ax.set_ylabel("Score")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "metric_comparison.png", dpi=180)
    plt.close()

    best = results.iloc[0]
    print("\nMODEL COMPARISON\n", results.to_string(index=False))
    print(f"\nHighest F1 model: {best['Model']} (F1={best['F1']:.4f})")
    print("Files saved: results/model_comparison.csv, results/metric_comparison.png, test_data.csv")
    print("Note: choose the final winner after reviewing the metric trade-offs, not F1 alone.")

if __name__ == "__main__":
    main()
