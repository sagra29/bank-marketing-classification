import os
import joblib
import pandas as pd
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report,
)

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Bank Marketing Classification", page_icon="🏦", layout="wide"
)

st.title("🏦 Bank Marketing Classification")
st.write(
    "Compare multiple machine learning classification models for predicting "
    "whether a bank customer will subscribe to a term deposit."
)


# --------------------------------------------------
# Model Files
# --------------------------------------------------

MODEL_FILES = {
    "Logistic Regression": "model/logistic_regression.joblib",
    "Decision Tree": "model/decision_tree.joblib",
    "KNN": "model/knn.joblib",
    "Naive Bayes": "model/naive_bayes.joblib",
    "Random Forest": "model/random_forest.joblib",
}


# --------------------------------------------------
# Load Model
# --------------------------------------------------


@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


# --------------------------------------------------
# Metric Calculation
# --------------------------------------------------


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, predictions),
        "AUC": roc_auc_score(y_test, probabilities),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1": f1_score(y_test, predictions, zero_division=0),
        "MCC": matthews_corrcoef(y_test, predictions),
    }

    return metrics, predictions


# --------------------------------------------------
# Dataset Information
# --------------------------------------------------

st.subheader("Dataset")

st.write(
    "This application uses the UCI Bank Marketing dataset. "
    "The classification objective is to predict whether a client "
    "will subscribe to a bank term deposit."
)

st.write(
    "**Dataset:** 45,211 instances, 16 input features and one binary "
    "target variable (`y`)."
)


# --------------------------------------------------
# Upload Test Data
# --------------------------------------------------

st.subheader("Upload Test Data")

uploaded_file = st.file_uploader("Upload the test CSV file", type=["csv"])

st.caption("You can upload the test_data.csv file provided in the GitHub repository.")


# --------------------------------------------------
# Process Uploaded Dataset
# --------------------------------------------------

if uploaded_file is not None:

    try:

        data = pd.read_csv(uploaded_file)

        st.success("Test data uploaded successfully.")

        st.write("### Uploaded Data Preview")
        st.dataframe(data.head(10), use_container_width=True)

        st.write(f"**Rows:** {data.shape[0]}  |  " f"**Columns:** {data.shape[1]}")

        # Target column validation
        if "y" not in data.columns:

            st.error(
                "The uploaded CSV must contain the target column `y` "
                "for model evaluation."
            )

            st.stop()

        # --------------------------------------------------
        # Prepare Features and Target
        # --------------------------------------------------

        X_test = data.drop(columns=["y"])

        y_test = data["y"].replace({"no": 0, "yes": 1})

        y_test = pd.to_numeric(y_test, errors="coerce")

        if y_test.isna().any():

            st.error(
                "The target column `y` must contain either " "`yes/no` or `1/0` values."
            )

            st.stop()

        y_test = y_test.astype(int)

        # --------------------------------------------------
        # Compare ALL Models
        # --------------------------------------------------

        st.subheader("Model Comparison on Uploaded Test Data")

        comparison_results = []

        for model_name, model_path in MODEL_FILES.items():

            model = load_model(model_path)

            metrics, _ = evaluate_model(model, X_test, y_test)

            comparison_results.append(
                {
                    "ML Model Name": model_name,
                    "Accuracy": metrics["Accuracy"],
                    "AUC": metrics["AUC"],
                    "Precision": metrics["Precision"],
                    "Recall": metrics["Recall"],
                    "F1": metrics["F1"],
                    "MCC": metrics["MCC"],
                }
            )

        comparison_df = pd.DataFrame(comparison_results)

        numeric_columns = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]

        comparison_display = comparison_df.copy()

        comparison_display[numeric_columns] = comparison_display[numeric_columns].round(
            4
        )

        st.dataframe(comparison_display, use_container_width=True, hide_index=True)

        # --------------------------------------------------
        # Select Individual Model
        # --------------------------------------------------

        st.subheader("Detailed Model Evaluation")

        selected_model_name = st.selectbox(
            "Select a classification model", list(MODEL_FILES.keys())
        )

        selected_model = load_model(MODEL_FILES[selected_model_name])

        metrics, predictions = evaluate_model(selected_model, X_test, y_test)

        # --------------------------------------------------
        # Display Metrics
        # --------------------------------------------------

        st.write(f"### {selected_model_name}")

        col1, col2, col3 = st.columns(3)

        col1.metric("Accuracy", f"{metrics['Accuracy']:.4f}")

        col2.metric("AUC", f"{metrics['AUC']:.4f}")

        col3.metric("Precision", f"{metrics['Precision']:.4f}")

        col4, col5, col6 = st.columns(3)

        col4.metric("Recall", f"{metrics['Recall']:.4f}")

        col5.metric("F1 Score", f"{metrics['F1']:.4f}")

        col6.metric("MCC Score", f"{metrics['MCC']:.4f}")

        # --------------------------------------------------
        # Confusion Matrix
        # --------------------------------------------------

        st.write("### Confusion Matrix")

        cm = confusion_matrix(y_test, predictions)

        confusion_df = pd.DataFrame(
            cm,
            index=["Actual No", "Actual Yes"],
            columns=["Predicted No", "Predicted Yes"],
        )

        st.dataframe(confusion_df, use_container_width=True)

        # --------------------------------------------------
        # Classification Report
        # --------------------------------------------------

        st.write("### Classification Report")

        report = classification_report(
            y_test,
            predictions,
            target_names=["No", "Yes"],
            output_dict=True,
            zero_division=0,
        )

        report_df = pd.DataFrame(report).transpose()

        st.dataframe(report_df.round(4), use_container_width=True)

    except Exception as error:
        st.error(f"Error processing the uploaded file: {error}")


else:
    st.info("Upload test_data.csv to evaluate and compare the classification models.")
