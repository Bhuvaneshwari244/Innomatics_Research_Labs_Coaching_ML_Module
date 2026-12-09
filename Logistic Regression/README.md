# 🎗️ Breast Cancer Classification Using Logistic Regression

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Classification-orange" />
  <img src="https://img.shields.io/badge/Algorithm-Logistic%20Regression-green" />
  <img src="https://img.shields.io/badge/Scikit--Learn-Modeling-f7931e?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Gradio-Interactive%20App-purple" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

## 🧰 Technologies, Languages & Techniques

| Category | Tools / Techniques |
|---|---|
| Programming Language | Python |
| Notebook Environment | Jupyter Notebook |
| Data Handling | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Algorithm | Binary Logistic Regression |
| Preprocessing | StandardScaler |
| Dataset | Breast Cancer Wisconsin Dataset |
| Model Evaluation | Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC |
| Model Persistence | Joblib |
| Interactive Application | Gradio |

---

## 📌 1. Project Overview

This project implements a **Logistic Regression classification model** to predict whether a breast tumour is **Malignant or Benign** using medical measurements from the Breast Cancer Wisconsin dataset.

The model learns patterns from 30 numerical input features and predicts one of two possible diagnosis classes.

This is a **supervised machine learning and binary classification problem** because the dataset contains labelled observations with two target classes.

**Project objective:** Build an end-to-end classification workflow, evaluate the model, save the trained model, and create an interactive prediction interface using Gradio.

> ⚠️ **Disclaimer:** This project is for educational and machine learning practice purposes only. It is not a clinically validated diagnostic system and must not be used to make medical decisions.

## 🎯 2. Problem Statement

The objective is to develop a machine learning model that classifies a breast tumour into one of two categories based on its numerical characteristics:

- **0 – Malignant:** Cancerous tumour.
- **1 – Benign:** Non-cancerous tumour.

The project demonstrates how Logistic Regression can be used to solve a binary classification problem.

## 📊 3. Dataset Description

The project uses the built-in **Breast Cancer Wisconsin dataset** available through `sklearn.datasets.load_breast_cancer()`.

| Dataset Detail | Value |
|---|---:|
| Total Records | 569 |
| Total Columns | 31 |
| Input Features | 30 |
| Target Variable | Diagnosis |
| Target Classes | 2 |
| Missing Values | None reported |
| Duplicate Records | None reported |

### Input Features

The dataset contains 30 numerical features describing tumour characteristics, including:

- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Concave Points
- Symmetry
- Fractal Dimension

These measurements are available in mean, standard error, and worst-value forms.

### Target Variable

The target column is `Diagnosis`:

| Target Value | Class |
|---|---|
| 0 | Malignant |
| 1 | Benign |

### Class Distribution

- Malignant: 212 records
- Benign: 357 records

## 🔄 4. End-to-End Machine Learning Workflow

### Step 1: Importing Libraries and Loading the Dataset
- Imported the required Python libraries.
- Loaded the Breast Cancer Wisconsin dataset using Scikit-learn.
- Converted the feature data into a Pandas DataFrame.
- Added the target column as `Diagnosis`.

### Step 2: Dataset Understanding
- Checked the dataset dimensions.
- Examined column names and data types.
- Reviewed the first few records.
- Studied the target classes and dataset structure.

### Step 3: Exploratory Data Analysis (EDA)
Performed exploratory analysis to understand the data before model training.

**Techniques used:**
- Missing-value analysis
- Duplicate-record checking
- Target class distribution
- Count plot
- Boxplots for outlier inspection
- Correlation analysis
- Correlation heatmap

### Step 4: Data Preprocessing
- Checked missing values and duplicate records.
- Reviewed numerical feature types.
- Prepared the dataset for machine learning.
- No additional categorical encoding was required because all input features were numerical.

### Step 5: Separating Input and Output Variables

Separated the dataset into:

- `X`: 30 independent input features.
- `y`: Target variable `Diagnosis`.

### Step 6: Train-Test Split

Split the dataset into training and testing subsets using an 80:20 ratio.

Used `stratify=y` to maintain the target class distribution in both subsets.

| Dataset | Records |
|---|---:|
| Training Data | 455 |
| Testing Data | 114 |

### Step 7: Feature Scaling

Applied **StandardScaler** to standardize numerical features.

- Used `fit_transform()` on training data.
- Used `transform()` on testing data.
- Fitted the scaler only on training data to prevent data leakage.

### Step 8: Model Building – Logistic Regression

Implemented the `LogisticRegression` algorithm from Scikit-learn.

Logistic Regression is a supervised learning algorithm used for classification. It uses the sigmoid function to estimate the probability of a sample belonging to a class.

Since the target contains two classes, Binary Logistic Regression was used.

### Step 9: Model Prediction

Used:
- `predict()` to generate the predicted class labels.
- `predict_proba()` to obtain the probability of each class.

### Step 10: Model Evaluation

Evaluated model performance using:

- Accuracy Score
- Confusion Matrix
- Classification Report
- Precision
- Recall
- F1-Score
- ROC Curve
- AUC Score

### Step 11: Threshold Experimentation

Compared the default classification threshold of 0.5 with an alternative threshold of 0.6.

This demonstrated how changing the classification threshold affects accuracy, precision, recall, and F1-score.

### Step 12: Individual Prediction

Selected an individual test record and passed it through the same scaler and trained model to generate a prediction and class probabilities.

### Step 13: Model Saving and Loading

Used Joblib to save and reload:
- `logistic_regression_model.pkl`
- `standard_scaler.pkl`

Both are required because future input data must be transformed using the same fitted scaler before prediction.

### Step 14: Gradio Application

Created an interactive web interface using Gradio.

**Application features:**
- Accepts 30 numerical input features.
- Predicts Malignant or Benign.
- Displays the probability for both classes.
- Provides an interactive prediction interface.

The notebook launches Gradio locally with `share=False`. This is a local application, not a publicly hosted deployment.

## 📈 5. Model Performance

The Logistic Regression model achieved the following results on the test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | **98.25%** |
| Precision (Benign class) | 98.61% |
| Recall (Benign class) | 98.61% |
| F1-Score (Benign class) | 98.61% |
| Malignant Recall | **97.62%** |
| ROC-AUC Score | **0.99537** |

### Confusion Matrix

| Actual / Predicted | Malignant | Benign |
|---|---:|---:|
| Malignant | 41 | 1 |
| Benign | 1 | 71 |

The model correctly classified 112 out of 114 test records.

**Note:** Precision, recall, and F1-score above refer to the positive class (Benign = 1), as calculated by the notebook. Malignant recall is reported separately because identifying malignant cases is particularly important in this educational classification exercise.

## 📉 6. Threshold Comparison

The notebook compares the default threshold (0.5) with a modified threshold (0.6).

| Metric | Threshold 0.5 | Threshold 0.6 |
|---|---:|---:|
| Accuracy | 98.25% | 95.61% |
| Precision | 98.61% | 98.55% |
| Recall | 98.61% | 94.44% |
| F1-Score | 98.61% | 96.45% |

This experiment illustrates that changing the threshold can affect the balance between precision and recall.

## 📁 7. Project Structure

```text
Logistic Regression/
│
├── Logistic_Regression.ipynb
│
├── logistic_regression_model.pkl
│
├── standard_scaler.pkl
│
└── README.md
```

## ⚙️ 8. Installation and Execution

### Prerequisites

- Python 3.x
- Jupyter Notebook
- Required Python libraries

### Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib gradio
```

### Run the Project

1. Clone the repository:

```bash
git clone https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module.git
```

2. Navigate to the project folder:

```bash
cd Innomatics_Research_Labs_Coaching_ML_Module
cd "Logistic Regression"
```

3. Open Jupyter Notebook:

```bash
jupyter notebook
```

4. Open `Logistic_Regression.ipynb`.
5. Execute the notebook cells in sequence.

## 🧠 9. Key Learnings

Through this project, I gained practical experience in:

- Understanding supervised machine learning.
- Solving binary classification problems.
- Exploring datasets using Pandas.
- Performing EDA and data visualization.
- Understanding correlation and outlier detection.
- Splitting data into training and testing sets.
- Applying feature scaling using StandardScaler.
- Building a Logistic Regression model.
- Understanding `predict()` and `predict_proba()`.
- Evaluating classification models using multiple metrics.
- Interpreting confusion matrices and ROC-AUC.
- Experimenting with classification thresholds.
- Saving and loading models using Joblib.
- Building an interactive interface using Gradio.

## 🚀 10. Future Improvements

- Compare Logistic Regression with other classification algorithms.
- Perform cross-validation.
- Experiment with hyperparameter tuning.
- Explore feature selection techniques.
- Evaluate the model on additional datasets.
- Improve the interactive application interface.

## 🏁 11. Conclusion

Successfully completed an end-to-end **Breast Cancer Classification project using Logistic Regression**.

The project covered the complete machine learning workflow, from dataset loading and exploratory analysis to model training, evaluation, model persistence, and interactive application development.

The model achieved **98.25% test accuracy** and a **0.99537 ROC-AUC score** on the selected test split.

This project strengthened my understanding of classification algorithms and practical machine learning implementation.

---

## 👩‍💻 Author

**Bhuvaneshwari Rebba**

GitHub: [Bhuvaneshwari244](https://github.com/Bhuvaneshwari244)

Project Repository: [Innomatics Research Labs – ML Module](https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module/tree/main/Logistic%20Regression)

---

⭐ If you find this project useful, feel free to explore the repository and share your feedback!
