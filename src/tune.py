
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "Delinquency_prediction_dataset.xlsx"
MODEL_DIR = ROOT_DIR / "models"

# Minimum acceptable precision
MIN_PRECISION = 0.25

# Load dataset
df = pd.read_excel(DATA_PATH)

# Clean employment labels
df["Employment_Status"] = (
    df["Employment_Status"]
    .str.strip()
    .str.lower()
    .replace({"emp": "employed"})
)

X = df.drop(columns=[
    "Customer_ID",
    "Delinquent_Account",
    "Month_1", "Month_2", "Month_3",
    "Month_4", "Month_5", "Month_6"
])

y = df["Delinquent_Account"]

numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

preprocessor = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), numeric_features),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(random_state=42))
])

param_grid = {
    "classifier__criterion": ["gini", "entropy"],
    "classifier__max_depth": [2, 3, 4, 5, None],
    "classifier__min_samples_split": [10, 20],
    "classifier__min_samples_leaf": [5, 10, 15],
    "classifier__class_weight": [None, "balanced"]
}

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Hyperparameter tuning
search = GridSearchCV(
    pipeline,
    param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

print("Starting hyperparameter tuning...")
search.fit(X_train, y_train)

best_model = search.best_estimator_

print("\nBest parameters:", search.best_params_)
print("Best CV F1:", round(search.best_score_, 4))

# Generate out-of-fold probabilities
print("\nFinding an appropriate decision threshold...")

oof_probabilities = cross_val_predict(
    best_model,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

precision_values, recall_values, thresholds = (
    precision_recall_curve(y_train, oof_probabilities)
)

# Calculate F1 for each threshold
f1_values = (
    2 * precision_values[:-1] * recall_values[:-1]
    / (precision_values[:-1] + recall_values[:-1] + 1e-10)
)

# Find thresholds meeting minimum precision
valid_indices = [
    i for i, precision in enumerate(precision_values[:-1])
    if precision >= MIN_PRECISION
]

if valid_indices:
    # Highest recall among thresholds meeting minimum precision
    best_recall = max(recall_values[i] for i in valid_indices)

    # Break recall ties using F1
    best_candidates = [
        i for i in valid_indices
        if recall_values[i] == best_recall
    ]

    best_index = max(
        best_candidates,
        key=lambda i: f1_values[i]
    )

    best_threshold = thresholds[best_index]

    print("Minimum precision requirement:", MIN_PRECISION)
    print("Selected threshold:", round(best_threshold, 4))
    print("Cross-validation precision:", round(
        precision_values[best_index], 4
    ))
    print("Cross-validation recall:", round(
        recall_values[best_index], 4
    ))
    print("Cross-validation F1:", round(
        f1_values[best_index], 4
    ))

else:
    # Avoid choosing an unreliable threshold
    best_threshold = 0.50

    print(
        "\nWARNING: No threshold achieved the minimum precision "
        "requirement."
    )
    print("Using default threshold:", best_threshold)

# Evaluate on untouched test data
test_probabilities = best_model.predict_proba(X_test)[:, 1]

# Default threshold
default_predictions = (test_probabilities >= 0.50).astype(int)

# Selected threshold
tuned_predictions = (
    test_probabilities >= best_threshold
).astype(int)


def evaluate_model(name, predictions):
    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print("Accuracy:", round(
        accuracy_score(y_test, predictions), 4
    ))
    print("Precision:", round(
        precision_score(y_test, predictions, zero_division=0), 4
    ))
    print("Recall:", round(
        recall_score(y_test, predictions, zero_division=0), 4
    ))
    print("F1 Score:", round(
        f1_score(y_test, predictions, zero_division=0), 4
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))


evaluate_model("Default Threshold (0.50)", default_predictions)
evaluate_model("Precision-Constrained Threshold", tuned_predictions)

# Save model and threshold
MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump({
    "model": best_model,
    "threshold": float(best_threshold),
    "minimum_precision": MIN_PRECISION
}, MODEL_DIR / "best_decision_tree_with_threshold.pkl")

print("\nModel and threshold saved successfully!")
