# 🌲 Random Forest Classifier – Iris Flower Species Classification

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest%20Classifier-blue)
![Python](https://img.shields.io/badge/Python-3.x-yellow)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Status](https://img.shields.io/badge/Project-Completed-success)

## 📌 Project Overview

This project implements a **Random Forest Classifier** to classify Iris flowers into three different species: Setosa, Versicolor, and Virginica.

Random Forest is a supervised Machine Learning algorithm that combines multiple Decision Trees to make predictions. By combining the predictions of several trees, it can improve classification performance and reduce the risk of overfitting compared with relying on a single decision tree.

The project follows an end-to-end Machine Learning workflow, including dataset loading, data exploration, preprocessing, model training, hyperparameter comparison, cross-validation, evaluation, feature importance analysis, and prediction on new data.

## 🎯 Problem Statement

The objective of this project is to develop a Machine Learning classification model that identifies the species of an Iris flower based on its sepal and petal measurements.

The model classifies each flower into one of three categories:

- Setosa
- Versicolor
- Virginica

This is a **supervised Machine Learning classification problem** because the dataset contains input features and their corresponding species labels.

## 🛠️ Technologies & Libraries Used

| Technology / Library | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning model implementation |
| Jupyter Notebook | Development environment |

## 📂 Dataset Information

**Dataset:** Iris Dataset

The Iris dataset is a popular dataset used for learning and practicing classification algorithms.

It originally contains 150 records, four numerical input features, and three flower species.

### Input Features

| Feature | Description |
|---|---|
| Sepal Length (cm) | Length of the sepal |
| Sepal Width (cm) | Width of the sepal |
| Petal Length (cm) | Length of the petal |
| Petal Width (cm) | Width of the petal |

### Target Variable

The target variable is `Species`.

| Encoded Value | Flower Species |
|---:|---|
| 0 | Setosa |
| 1 | Versicolor |
| 2 | Virginica |

### Data Preparation

- Loaded the Iris dataset using Scikit-learn.
- Converted the dataset into a Pandas DataFrame.
- Checked the dataset shape, data types, missing values, and duplicate records.
- Removed one duplicate record.
- Final dataset contained **149 rows**.

## 🔄 Machine Learning Workflow

1. **Import Libraries:** Imported the required Python libraries.
2. **Load Dataset:** Loaded the Iris dataset from Scikit-learn.
3. **Data Understanding:** Examined the dataset dimensions, columns, and statistical information.
4. **Data Cleaning:** Checked missing values and removed one duplicate record.
5. **Exploratory Data Analysis:** Analyzed the distribution and relationships between flower measurements.
6. **Feature Selection:** Selected the four flower measurements as independent variables.
7. **Target Selection:** Selected `Species` as the dependent variable.
8. **Train-Test Split:** Split the dataset into 80% training and 20% testing data using stratification.
9. **Model Building:** Implemented the Random Forest Classifier.
10. **Hyperparameter Comparison:** Compared different model configurations using 5-fold Stratified Cross-Validation.
11. **Model Training:** Trained the selected Random Forest model.
12. **Model Evaluation:** Evaluated the model using accuracy, confusion matrix, precision, recall, and F1-score.
13. **Feature Importance:** Identified the features that contributed most to the model's predictions.
14. **New Prediction:** Predicted the species of a new Iris flower.

## 🌲 Algorithm: Random Forest Classifier

Random Forest is a supervised Machine Learning algorithm used for classification and regression tasks.

It is an ensemble learning technique that combines multiple Decision Trees.

### How Random Forest Works

1. Creates multiple random samples from the training dataset.
2. Builds a Decision Tree for each sample.
3. Each tree makes an independent prediction.
4. Combines the predictions from all trees.
5. For classification, the final prediction is selected through majority voting.

### Important Hyperparameters

| Hyperparameter | Description |
|---|---|
| `n_estimators` | Number of Decision Trees in the forest |
| `max_depth` | Maximum depth of each Decision Tree |
| `criterion` | Function used to measure the quality of a split |
| `random_state` | Controls randomness for reproducibility |

## ⚙️ Hyperparameter Comparison

Different Random Forest configurations were evaluated using 5-fold Stratified Cross-Validation.

| n_estimators | max_depth | criterion | Mean CV Accuracy |
|---:|---:|---|---:|
| 50 | 3 | gini | 0.940217 |
| 100 | 5 | gini | 0.931884 |
| 150 | 10 | gini | 0.931884 |
| 100 | None | entropy | 0.931884 |
| 200 | None | entropy | 0.931884 |

The best cross-validation accuracy was obtained with:

- `n_estimators = 50`
- `max_depth = 3`
- `criterion = 'gini'`
- `random_state = 42`

## 📊 Model Configuration

- Algorithm: `RandomForestClassifier`
- Number of trees: `50`
- Maximum depth: `3`
- Criterion: `gini`
- Train-test split: `80:20`
- Random state: `42`
- Cross-validation: 5-fold StratifiedKFold

### Dataset Split

| Dataset | Number of Records |
|---|---:|
| Training data | 119 |
| Testing data | 30 |
| Total cleaned records | 149 |

## 📈 Model Evaluation

The trained model achieved the following test results:

<badge color="success">Test Accuracy: 96.67%</badge>

### Classification Metrics

| Metric | Setosa | Versicolor | Virginica |
|---|---:|---:|---:|
| Precision | 1.00 | 1.00 | 0.91 |
| Recall | 1.00 | 0.90 | 1.00 |
| F1-Score | 1.00 | 0.95 | 0.95 |
| Support | 10 | 10 | 10 |

### Confusion Matrix

```text
[[10  0  0]
 [ 0  9  1]
 [ 0  0 10]]
```

**Interpretation:**

- All 10 Setosa flowers were classified correctly.
- 9 out of 10 Versicolor flowers were classified correctly.
- All 10 Virginica flowers were classified correctly.
- One Versicolor flower was incorrectly classified as Virginica.

Overall, the model correctly classified **29 out of 30 test records**.

## 🌟 Feature Importance Analysis

Feature importance helps identify which input features contribute most to the model's predictions.

| Feature | Importance |
|---|---:|
| Petal Width (cm) | 0.447482 |
| Petal Length (cm) | 0.418451 |
| Sepal Length (cm) | 0.118741 |
| Sepal Width (cm) | 0.015326 |

**Key Observation:**

Petal width and petal length were the most important features for classifying Iris flower species in this model.

Together, they contributed approximately **86.59%** of the total feature importance.

## 🌸 New Flower Prediction

The trained model was tested with a new flower having the following measurements:

```python
[5.1, 3.5, 1.4, 0.2]
```

The model predicted:

**Predicted Species: Setosa**

## 📉 Visualizations

The notebook includes visualizations to understand the dataset and model performance:

- Species distribution analysis.
- Feature relationship visualizations.
- Confusion matrix.
- Feature importance chart.

## 💡 Key Learnings

Through this project, I learned:

- How to implement a Random Forest Classifier using Scikit-learn.
- How to work with the Iris dataset.
- How to inspect and clean a dataset.
- How to select features and target variables.
- How to perform stratified train-test splitting.
- How ensemble learning works.
- How Random Forest combines multiple Decision Trees.
- How to compare hyperparameters using cross-validation.
- How to evaluate classification models.
- How to interpret accuracy, precision, recall, and F1-score.
- How to read a confusion matrix.
- How to analyze feature importance.
- How to make predictions on new data.

## 📁 Project Structure

```text
Random Forest/
│
├── Task_2_Random_Forest_Classifier.ipynb
└── README.md
```

*Update the notebook filename if your uploaded file uses a different name.*

## 🚀 Conclusion

This project demonstrates the implementation of a Random Forest Classifier for Iris flower species classification.

By comparing different hyperparameter configurations and evaluating the selected model, I gained practical experience in ensemble learning, classification, cross-validation, model evaluation, and feature importance analysis.

The model achieved **96.67% test accuracy**, correctly classifying 29 out of 30 test samples.

**This project is part of my Machine Learning learning journey with Innomatics Research Labs.**

---

⭐ If you find this project useful, feel free to explore the repository and share your feedback!
