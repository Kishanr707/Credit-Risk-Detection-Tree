
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "Delinquency_prediction_dataset.xlsx"
MODEL_DIR = ROOT_DIR / "models"

# Load dataset
df = pd.read_excel(DATA_PATH)

print("Dataset loaded:", df.shape)

# Clean employment labels
df["Employment_Status"] = (
    df["Employment_Status"]
    .astype(str)
    .str.strip()
    .str.lower()
    .replace({"emp": "employed"})
)

# Exclude identifier, target and monthly history for now
X = df.drop(columns=[
    "Customer_ID",
    "Delinquent_Account",
    "Month_1", "Month_2", "Month_3",
    "Month_4", "Month_5", "Month_6"
])

y = df["Delinquent_Account"]

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

# Preprocessing
preprocessor = ColumnTransformer([
    ("numeric", SimpleImputer(strategy="median"), numeric_features),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])

# Same split for every model
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Majority-class baseline
baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)
baseline_pred = baseline.predict(X_test)

# Compare ordinary and balanced Decision Trees
models = {
    "Ordinary Decision Tree": None,
    "Balanced Decision Tree": "balanced"
}

MODEL_DIR.mkdir(parents=True, exist_ok=True)

for name, class_weight in models.items():

    classifier = DecisionTreeClassifier(
        criterion="gini",
        max_depth=4,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight=class_weight,
        random_state=42
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print("Accuracy:",
          round(accuracy_score(y_test, predictions), 4))

    print("Precision:",
          round(precision_score(
              y_test, predictions, zero_division=0
          ), 4))

    print("Recall:",
          round(recall_score(
              y_test, predictions, zero_division=0
          ), 4))

    print("F1 Score:",
          round(f1_score(
              y_test, predictions, zero_division=0
          ), 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, zero_division=0
    ))

    filename = (
        "decision_tree_balanced.pkl"
        if class_weight == "balanced"
        else "decision_tree_ordinary.pkl"
    )

    joblib.dump(model, MODEL_DIR / filename)

# Print baseline results
print("\n" + "=" * 45)
print("MAJORITY CLASS BASELINE")
print("=" * 45)

print("Accuracy:", accuracy_score(y_test, baseline_pred))
print("Precision:", precision_score(
    y_test, baseline_pred, zero_division=0
))
print("Recall:", recall_score(
    y_test, baseline_pred, zero_division=0
))
print("F1 Score:", f1_score(
    y_test, baseline_pred, zero_division=0
))

print("\nComparison completed!")
