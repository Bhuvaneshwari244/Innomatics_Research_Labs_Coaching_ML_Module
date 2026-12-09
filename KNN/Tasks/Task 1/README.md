# 💵 Banknote Authentication Using K-Nearest Neighbors (KNN) Classification

<p align="center">
  <strong>Machine Learning Project | Classification | Supervised Learning</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Supervised%20Learning-orange" />
  <img src="https://img.shields.io/badge/Algorithm-KNN-green" />
  <img src="https://img.shields.io/badge/Scikit--Learn-ML%20Library-yellow?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

---

## 📌 Project Overview

This project implements a **K-Nearest Neighbors (KNN) Classification algorithm** to identify whether a banknote is **genuine or forged** based on statistical features extracted from images of banknotes.

The project follows an end-to-end Machine Learning workflow, including data loading, data inspection, Exploratory Data Analysis (EDA), preprocessing, feature scaling, model training, evaluation, distance metric comparison, and prediction on unseen data.

The main objective is to understand how the KNN algorithm works and how distance-based classification can be used to solve a real-world binary classification problem.

## 🎯 Problem Statement

In financial systems, identifying forged banknotes is important for preventing financial fraud.

Manually verifying banknotes can be time-consuming. Machine Learning can help automate this process by learning patterns from previously identified genuine and forged banknotes.

**Objective:** Build a Machine Learning classification model that predicts whether a banknote is genuine or forged using four numerical features.

## 📂 Dataset Information

**Dataset Name:** Banknote Authentication Dataset

**File Name:** `data_banknote_authentication.txt`

**Dataset Shape:** 1,372 rows × 5 columns

The dataset contains four independent numerical features and one target column.

### Dataset Features

| Feature | Description |
|---|---|
| Variance | Variance of the Wavelet Transformed image |
| Skewness | Skewness of the Wavelet Transformed image |
| Curtosis | Curtosis of the Wavelet Transformed image |
| Entropy | Entropy of the image |
| Class | Target variable indicating genuine or forged banknote |

### Target Variable

| Class Value | Meaning |
|---|---|
| 0 | Genuine Banknote |
| 1 | Forged Banknote |

### Dataset Summary

- Total records: **1,372**
- Total columns: **5**
- Independent features: **4**
- Target column: **1**
- Missing values: **0**
- Duplicate records detected: **24**
- Genuine banknotes: **762**
- Forged banknotes: **610**

## 🛠️ Technologies and Libraries Used

| Technology / Library | Purpose |
|---|---|
| Python | Programming language |
| Jupyter Notebook | Development environment |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning implementation |

## 🧠 Machine Learning Concepts Used

### 1. Supervised Learning

Supervised Learning is a Machine Learning approach in which a model learns from labeled training data.

In this project, the model learns from banknote measurements along with their known class labels.

### 2. Classification

Classification is a supervised learning technique used to predict discrete categories or class labels.

This project performs **Binary Classification** because there are two possible outcomes:

- Genuine (0)
- Forged (1)

### 3. K-Nearest Neighbors (KNN)

K-Nearest Neighbors is a supervised Machine Learning algorithm used for classification and regression.

It predicts the class of a new data point by identifying the nearest data points in the training dataset.

**How KNN works:**

1. Select the value of K.
2. Calculate the distance between the new data point and training data points.
3. Identify the K nearest neighbors.
4. Count the class labels of those neighbors.
5. Assign the majority class to the new data point.

**K value used:** 5

### Why KNN Was Selected

- It is simple and beginner-friendly.
- It is easy to understand and implement.
- It works well for numerical datasets.
- It does not require a complex model-training process.
- It is useful for understanding distance-based classification.

### Why Feature Scaling Is Important

KNN calculates distances between data points.

If features have different numerical ranges, features with larger values can dominate the distance calculation.

Therefore, feature scaling is important.

This project uses **StandardScaler** to standardize the numerical features.

## 🔄 Project Workflow

The project follows these steps:

1. Import required libraries.
2. Load the dataset.
3. Understand the dataset structure.
4. Perform data inspection.
5. Check missing values.
6. Identify duplicate records.
7. Perform Exploratory Data Analysis (EDA).
8. Separate independent and dependent variables.
9. Split the dataset into training and testing sets.
10. Apply feature scaling.
11. Build the KNN classification model.
12. Train the model.
13. Make predictions.
14. Evaluate model performance.
15. Compare different distance metrics.
16. Predict the class of unseen data.

## 📊 Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the dataset, identify patterns, examine feature distributions, and understand relationships between variables.

### EDA Operations Performed

**1. Display the first five records**

Used to understand the structure and values of the dataset.

```python
df.head()
```

**2. Check dataset dimensions**

```python
df.shape
```

Returns the number of rows and columns.

**3. Understand dataset information**

```python
df.info()
```

Displays column names, data types, and non-null counts.

**4. Generate descriptive statistics**

```python
df.describe()
```

Provides statistical information such as mean, standard deviation, minimum, maximum, and quartiles.

**5. Check missing values**

```python
df.isnull().sum()
```

Identifies missing values in each column.

**6. Check duplicate records**

```python
df.duplicated().sum()
```

Identifies the number of duplicate rows.

**7. Analyze target distribution**

```python
df['Class'].value_counts()
```

Displays the number of records belonging to each class.

**8. Visualize class distribution**

A count plot is used to understand the distribution of genuine and forged banknotes.

**9. Analyze feature distributions**

Histograms are used to understand the distribution of numerical features.

**10. Analyze feature correlations**

A correlation heatmap is used to understand relationships between numerical variables.

## ⚙️ Data Preprocessing

Data preprocessing prepares raw data for Machine Learning.

The following operations were performed:

- Inspected the dataset.
- Checked missing values.
- Identified duplicate records.
- Separated independent features and the target variable.
- Split the data into training and testing sets.
- Applied feature scaling.

**Important data-quality note:** The notebook identified 24 duplicate records, but they were not removed before the train-test split. Therefore, identical records may appear in both training and testing sets. This can make the reported test accuracy overly optimistic. Duplicate-aware splitting and validation are recommended before treating the accuracy as a reliable estimate of real-world performance.

## 🎯 Feature Selection

The independent variables (X) and dependent variable (y) are separated.

**Independent variables (X):**

- Variance
- Skewness
- Curtosis
- Entropy

**Dependent variable (y):**

- Class

The independent variables are used to predict the target class.

## ✂️ Train-Test Split

The dataset is divided into two parts:

- **Training data (80%):** Used to train the model.
- **Testing data (20%):** Used to evaluate the model on data not used for fitting.

The project uses:

```python
train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

### Parameters Explained

| Parameter | Purpose |
|---|---|
| X | Independent features |
| y | Target variable |
| test_size=0.2 | Allocates 20% of data for testing |
| random_state=42 | Ensures reproducibility |
| stratify=y | Maintains class proportions in both sets |

**Split results:**

- Training records: 1,097
- Testing records: 275

## 📏 Feature Scaling Using StandardScaler

StandardScaler standardizes numerical features by removing the mean and scaling them to unit variance.

The formula is:

\[
Z = \frac{X-\mu}{\sigma}
\]

Where:

- X = Original feature value
- μ = Mean of the feature
- σ = Standard deviation
- Z = Standardized value

### Implementation

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)
```

### Important Functions

| Function | Purpose |
|---|---|
| StandardScaler() | Creates the scaling object |
| fit_transform() | Learns training data statistics and scales training data |
| transform() | Scales testing data using training data statistics |

**Why do we use `fit_transform()` on training data and only `transform()` on testing data?**

We calculate the mean and standard deviation using training data only. Applying the same learned values to testing data prevents data leakage.

## 🤖 Model Building – KNN Classification

The KNN algorithm is implemented using Scikit-learn.

### Import KNN Classifier

```python
from sklearn.neighbors import KNeighborsClassifier
```

### Create the Model

```python
knn = KNeighborsClassifier(
    n_neighbors=5,
    metric='minkowski'
)
```

### Parameters Explained

| Parameter | Purpose |
|---|---|
| n_neighbors=5 | Considers the five nearest neighbors |
| metric='minkowski' | Uses the Minkowski distance metric |

### Train the Model

```python
knn.fit(X_train_scaled, y_train)
```

The `fit()` method trains the KNN model using the scaled training features and their corresponding labels.

### Make Predictions

```python
y_pred = knn.predict(X_test_scaled)
```

The `predict()` method predicts the class labels for the testing dataset.

## 📈 Model Evaluation

Model evaluation helps measure how well the trained model performs on testing data.

### Evaluation Metrics

**1. Accuracy**

Accuracy measures the proportion of correctly predicted observations.

\[
Accuracy = \frac{Correct\ Predictions}{Total\ Predictions}
\]

**2. Precision**

Precision measures how many positive predictions are actually positive.

\[
Precision = \frac{TP}{TP+FP}
\]

**3. Recall**

Recall measures how many actual positive observations are correctly identified.

\[
Recall = \frac{TP}{TP+FN}
\]

**4. F1-Score**

F1-score is the harmonic mean of precision and recall.

\[
F1 = 2 \times \frac{Precision \times Recall}{Precision+Recall}
\]

### Functions Used for Evaluation

```python
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
```

| Function | Purpose |
|---|---|
| accuracy_score() | Calculates classification accuracy |
| classification_report() | Displays precision, recall, F1-score, and support |
| confusion_matrix() | Displays correct and incorrect predictions by class |

### Model Performance

<details>
<summary><strong>Click to view classification results</strong></summary>

| Metric | Class 0 – Genuine | Class 1 – Forged |
|---|---:|---:|
| Precision | 1.00 | 1.00 |
| Recall | 1.00 | 1.00 |
| F1-Score | 1.00 | 1.00 |

**Test Accuracy: 100%**

The model correctly classified all 275 testing observations in this particular split.

**Note:** This result should be interpreted cautiously because duplicate records were detected but not removed before splitting.

</details>

## 📐 Distance Metric Comparison

KNN uses distance calculations to identify the nearest neighbors.

In this project, different distance metrics were compared to understand their effect on model performance.

### Distance Metrics Used

| Distance Metric | Accuracy |
|---|---:|
| Minkowski | 100.00% |
| Manhattan | 100.00% |
| Hamming | 48.36% |
| Chebyshev | 100.00% |

### 1. Minkowski Distance

Minkowski is a generalized distance metric.

It can represent different distance calculations depending on its parameter p.

### 2. Manhattan Distance

Manhattan distance calculates the sum of absolute differences between two data points.

### 3. Hamming Distance

Hamming distance measures the number of positions at which corresponding values differ.

It is generally more suitable for categorical or binary representations than continuous numerical measurements.

### 4. Chebyshev Distance

Chebyshev distance calculates the maximum absolute difference between corresponding feature values.

### Comparison Result

Minkowski, Manhattan, and Chebyshev achieved 100% accuracy on the selected test split, while Hamming achieved 48.36%.

**Conclusion:** Hamming distance performed poorly for this continuous numerical dataset. However, the other 100% results should also be validated using duplicate-aware splitting and additional evaluation.

## 🔍 Prediction on Unseen Data

After training and evaluating the model, a new data point was created using the median values of the features.

The trained scaler was used to transform the new data before prediction.

The model predicted:

**Predicted Class: 0 – Genuine Banknote**

This demonstrates how the trained model can classify a new observation.

## 📌 Important Python Functions and Methods Used

| Function / Method | Explanation |
|---|---|
| `read_csv()` | Loads the dataset into a DataFrame |
| `head()` | Displays the first five rows |
| `tail()` | Displays the last five rows |
| `shape` | Returns the number of rows and columns |
| `info()` | Displays dataset structure and data types |
| `describe()` | Generates descriptive statistics |
| `isnull()` | Identifies missing values |
| `sum()` | Calculates the total of values |
| `duplicated()` | Identifies duplicate records |
| `value_counts()` | Counts unique values |
| `histplot()` | Creates a histogram |
| `countplot()` | Displays category counts |
| `heatmap()` | Visualizes a correlation matrix |
| `train_test_split()` | Splits data into training and testing sets |
| `StandardScaler()` | Standardizes numerical features |
| `fit_transform()` | Learns and applies scaling |
| `transform()` | Applies previously learned scaling |
| `KNeighborsClassifier()` | Creates the KNN classification model |
| `fit()` | Trains the model |
| `predict()` | Predicts class labels |
| `accuracy_score()` | Calculates accuracy |
| `classification_report()` | Displays classification metrics |
| `confusion_matrix()` | Evaluates correct and incorrect predictions |

## 💡 Key Learnings

Through this project, I learned:

- How to understand and inspect a real-world dataset.
- How to perform Exploratory Data Analysis.
- How to identify missing and duplicate records.
- How to separate independent and dependent variables.
- How to split a dataset into training and testing sets.
- Why feature scaling is important for distance-based algorithms.
- How the KNN classification algorithm works.
- How to train a Machine Learning model using Scikit-learn.
- How to evaluate classification performance.
- How to compare different distance metrics.
- How to make predictions on unseen data.
- Why data leakage and duplicate records can affect model evaluation.

## 🚀 Future Improvements

The project can be improved further by:

1. Removing duplicate records before model training and evaluation.
2. Using a duplicate-aware train-test split.
3. Applying cross-validation for more reliable evaluation.
4. Experimenting with different K values.
5. Performing hyperparameter tuning.
6. Comparing KNN with other classification algorithms such as Decision Tree, Random Forest, and Logistic Regression.
7. Evaluating the model on an independent dataset.
8. Deploying the trained model using Streamlit or Flask.

## 📁 Project Structure

```text
Task 1/
│
├── KNN Task1.ipynb
│
├── data_banknote_authentication.txt
│
└── README.md
```

*The structure above illustrates the main notebook, dataset, and README files used for this project.*

## ▶️ How to Run This Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module.git
```

### Step 2: Navigate to the Project Folder

Open the repository and navigate to:

```text
KNN/Tasks/Task 1/
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Step 4: Open Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Run the Notebook

Open `KNN Task1.ipynb` and execute the cells sequentially.

## 🏁 Conclusion

This project demonstrates the implementation of the **K-Nearest Neighbors (KNN) Classification algorithm** for banknote authentication.

By using statistical features such as Variance, Skewness, Curtosis, and Entropy, the model classifies banknotes into genuine and forged categories.

The project provided practical experience in data preprocessing, Exploratory Data Analysis, feature scaling, model building, classification evaluation, and distance metric comparison.

Although the notebook achieved 100% test accuracy on the selected split, duplicate records need to be handled before drawing conclusions about real-world model performance.

Overall, this project strengthened my understanding of supervised Machine Learning and distance-based classification.

---

## 👩‍💻 Author

**Bhuvaneshwari Rebba**

Machine Learning | Data Analytics | Python | Artificial Intelligence

🔗 **GitHub Profile:**  
https://github.com/Bhuvaneshwari244

🔗 **Project Repository:**  
https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module

## 🙏 Acknowledgement

I would like to express my sincere gratitude to **Innomatics Research Labs** for providing the learning opportunity and guidance to work on practical Machine Learning assignments.

Special thanks to my trainers, mentors, and the entire team for their continuous support, encouragement, and valuable feedback throughout my learning journey.

---

<p align="center">
  ⭐ If you find this project useful, feel free to explore the repository and share your feedback!
</p>
