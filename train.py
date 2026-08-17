import os
import joblib
import pandas as pd

from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
)

# --------------------------------------------------
# 1. Load Dataset
# --------------------------------------------------

print("Loading dataset...")

bank_marketing = fetch_ucirepo(id=222)

X = bank_marketing.data.features.copy()
y = bank_marketing.data.targets["y"].copy()

print("Dataset shape:", X.shape)


# --------------------------------------------------
# 2. Encode Target
# --------------------------------------------------

y = y.map({"no": 0, "yes": 1})


# --------------------------------------------------
# 3. Identify Numerical and Categorical Columns
# --------------------------------------------------

numerical_columns = X.select_dtypes(include=["number"]).columns.tolist()

categorical_columns = X.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

print("\nNumerical columns:")
print(numerical_columns)

print("\nCategorical columns:")
print(categorical_columns)


# --------------------------------------------------
# 4. Train-Test Split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 5. Preprocessing
# --------------------------------------------------

numerical_transformer = Pipeline(
    steps=[("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_columns),
        ("cat", categorical_transformer, categorical_columns),
    ]
)


# --------------------------------------------------
# 6. Define Models
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
}


# --------------------------------------------------
# 7. Train and Evaluate Models
# --------------------------------------------------

results = []

os.makedirs("model", exist_ok=True)

for model_name, classifier in models.items():

    print(f"\nTraining {model_name}...")

    pipeline = Pipeline(
        steps=[("preprocessor", preprocessor), ("classifier", classifier)]
    )

    pipeline.fit(X_train, y_train)

    # Predictions on the COMPLETE test set
    y_pred = pipeline.predict(X_test)
    y_probability = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_probability)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)

    results.append(
        {
            "ML Model Name": model_name,
            "Accuracy": accuracy,
            "AUC": auc,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "MCC": mcc,
        }
    )

    # Save complete preprocessing + model pipeline
    file_name = model_name.lower().replace(" ", "_") + ".joblib"

    joblib.dump(pipeline, os.path.join("model", file_name))

    print(f"{model_name} completed.")


# --------------------------------------------------
# 8. Save Model Comparison Results
# --------------------------------------------------

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print("=" * 100)

print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

results_df.to_csv("model_results.csv", index=False)


# --------------------------------------------------
# 9. Create Test Data for Streamlit
# --------------------------------------------------

# Keep features + actual target so Streamlit can calculate
# evaluation metrics after the file is uploaded.
test_data = X_test.copy()

test_data["y"] = y_test.map({0: "no", 1: "yes"})

# Save a smaller sample for Streamlit/demo use.
# Model metrics above are still calculated using the FULL test set.
sample_size = min(1000, len(test_data))

test_data = test_data.sample(n=sample_size, random_state=42)

test_data.to_csv("test_data.csv", index=False)


# --------------------------------------------------
# 10. Done
# --------------------------------------------------

print(f"\ntest_data.csv created with {len(test_data)} rows.")
print("model_results.csv created.")
print("All trained models saved inside model/ folder.")
print("Training complete.")
