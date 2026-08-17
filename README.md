# Bank Marketing Classification

## a. Problem Statement

The objective of this project is to build and compare multiple machine learning classification models for predicting whether a bank customer will subscribe to a term deposit.

Five classification algorithms are implemented and evaluated on the same dataset:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbors (KNN)
4. Gaussian Naive Bayes
5. Random Forest Classifier

The models are evaluated using Accuracy, AUC Score, Precision, Recall, F1 Score, and Matthews Correlation Coefficient (MCC).

An interactive Streamlit application is also provided to upload test data, compare model performance, and view detailed evaluation results.

---

## b. Dataset Description

**Dataset:** Bank Marketing
**Source:** UCI Machine Learning Repository
**UCI Dataset ID:** 222

The dataset contains data from direct marketing campaigns of a Portuguese banking institution. The classification target is to predict whether a client subscribes to a term deposit.

### Dataset Characteristics

* Number of instances: **45,211**
* Number of input features: **16**
* Target variable: **y**
* Classification type: **Binary Classification**
* Target classes:

  * `no` — Client did not subscribe to a term deposit
  * `yes` — Client subscribed to a term deposit

The dataset contains both numerical and categorical features.

### Input Features

* age
* job
* marital
* education
* default
* balance
* housing
* loan
* contact
* day_of_week
* month
* duration
* campaign
* pdays
* previous
* poutcome

### Data Preprocessing

The following preprocessing steps were applied:

* Missing numerical values were replaced using median imputation.
* Missing categorical values were replaced using the most frequent category.
* Numerical features were standardized using `StandardScaler`.
* Categorical features were transformed using one-hot encoding.
* Unknown categories were ignored during prediction to support uploaded test data.
* The target variable was encoded as:

  * `no = 0`
  * `yes = 1`
* An 80:20 train-test split was used.
* Stratified sampling was used to maintain the original target class distribution in both the training and test sets.

---

## c. GitHub Repository Link

**GitHub Repository:** `https://github.com/sagra29/bank-marketing-classification.git`

---

## d. Models Used

The following results were obtained on the complete test set containing 9,043 records.

| ML Model Name             |   Accuracy |        AUC |  Precision |     Recall |         F1 |        MCC |
| ------------------------- | ---------: | ---------: | ---------: | ---------: | ---------: | ---------: |
| Logistic Regression       |     0.8991 |     0.9006 |     0.6347 |     0.3251 |     0.4300 |     0.4067 |
| Decision Tree             |     0.8713 |     0.6971 |     0.4518 |     0.4698 |     0.4606 |     0.3877 |
| K-Nearest Neighbors (KNN) |     0.8967 |     0.8183 |     0.6054 |     0.3365 |     0.4326 |     0.4008 |
| Gaussian Naive Bayes      |     0.8519 |     0.8021 |     0.3946 | **0.4972** |     0.4400 |     0.3591 |
| **Random Forest**         | **0.9040** | **0.9184** | **0.6547** |     0.3800 | **0.4809** | **0.4515** |

---

## e. Observations on Model Performance

| ML Model Name             | Observation about Model Performance                                                                                                                                                                                                                 |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Logistic Regression       | Logistic Regression achieved strong overall performance with an accuracy of 89.91% and an AUC of 0.9006. It also achieved good precision, but its lower recall indicates that it missed a considerable number of customers who actually subscribed. |
| Decision Tree             | The Decision Tree achieved an accuracy of 87.13%. Its recall was higher than Logistic Regression and KNN, but its lower AUC and precision indicate weaker overall discrimination and more false-positive predictions.                               |
| K-Nearest Neighbors (KNN) | KNN achieved an accuracy of 89.67%. Its performance was close to Logistic Regression in terms of accuracy and F1 score, although its AUC was lower.                                                                                                 |
| Gaussian Naive Bayes      | Naive Bayes achieved the lowest overall accuracy at 85.19%, but produced the **highest recall of 0.4972**. This means it detected a larger proportion of actual subscribers, although this came at the cost of lower precision.                     |
| Random Forest             | Random Forest achieved the best overall performance. It produced the highest Accuracy (0.9040), AUC (0.9184), Precision (0.6547), F1 Score (0.4809), and MCC (0.4515) among the evaluated models.                                                   |
| **Overall Winner**        | **Random Forest** is selected as the overall winner because it achieved the strongest performance across most of the evaluation metrics and provided the highest AUC and MCC scores.                                                                |

---

## Streamlit Application

**Live Application:** `https://bank-marketing-classification-models.streamlit.app/`

The Streamlit application allows users to:

* Upload a CSV test dataset.
* Preview the uploaded data.
* Compare all implemented classification models.
* Select an individual model for detailed evaluation.
* View Accuracy, AUC, Precision, Recall, F1 Score, and MCC.
* View a confusion matrix.
* View a classification report.

The repository includes `test_data.csv`, which can be uploaded directly to the Streamlit application for testing.

---

## Project Structure

```text
bank-marketing-classification/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
├── test_data.csv
├── model_results.csv
│
└── model/
    ├── logistic_regression.joblib
    ├── decision_tree.joblib
    ├── knn.joblib
    ├── naive_bayes.joblib
    └── random_forest.joblib
```

---

## Running the Project Locally

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the models

```bash
python train.py
```

This downloads the Bank Marketing dataset from the UCI Machine Learning Repository, trains all classification models, evaluates them, and saves the trained model pipelines.

### 3. Start the Streamlit application

```bash
streamlit run app.py
```

### 4. Test the application

Upload the provided `test_data.csv` file and select any classification model to view its evaluation results.
