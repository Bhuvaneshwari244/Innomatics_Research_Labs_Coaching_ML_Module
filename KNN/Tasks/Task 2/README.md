# 🏗️ Concrete Compressive Strength Prediction Using KNN Regression

<p align="center">
  <strong>Machine Learning Project | Supervised Learning | Regression</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Supervised%20Learning-orange" />
  <img src="https://img.shields.io/badge/Algorithm-KNN%20Regression-green" />
  <img src="https://img.shields.io/badge/Library-Scikit--Learn-yellow?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

---

## 📌 Project Overview

This project implements the **K-Nearest Neighbors (KNN) Regression algorithm** to predict the compressive strength of concrete based on its composition and age.

Concrete strength depends on several factors, including cement, water, aggregates, supplementary cementitious materials, chemical admixtures, and curing age.

In this project, a Machine Learning model learns the relationship between these input features and the concrete's compressive strength. It then predicts a continuous numerical value representing the expected strength in **Megapascals (MPa)**.

The project follows an end-to-end Machine Learning workflow, including:

- Data loading and inspection
- Data cleaning
- Exploratory Data Analysis (EDA)
- Feature and target separation
- Train-test splitting
- Feature scaling
- KNN Regression model building
- Model evaluation
- Distance metric comparison
- Prediction on unseen data

## 🎯 Problem Statement

Concrete compressive strength is an important property used to assess the load-bearing capacity and quality of concrete.

The strength of concrete is influenced by its ingredients and curing age. Estimating its strength using these variables can help understand the relationship between concrete composition and performance.

**Objective:** Build a Machine Learning regression model that predicts the compressive strength of concrete using its mixture ingredients and age.

## 📂 Dataset Information

**Dataset:** Concrete Compressive Strength Dataset

**Dataset File:** `Concrete_Data.xls`

**Original Dataset Shape:** 1,030 rows × 9 columns

**Dataset after duplicate removal:** 1,005 rows × 9 columns

The dataset contains eight independent numerical features and one dependent numerical target variable.

### Dataset Features

| Feature | Description |
|---|---|
| Cement | Quantity of cement in kg per cubic metre of concrete |
| Blast Furnace Slag | Quantity of blast furnace slag in kg per cubic metre |
| Fly Ash | Quantity of fly ash in kg per cubic metre |
| Water | Quantity of water in kg per cubic metre |
| Superplasticizer | Quantity of superplasticizer in kg per cubic metre |
| Coarse Aggregate | Quantity of coarse aggregate in kg per cubic metre |
| Fine Aggregate | Quantity of fine aggregate in kg per cubic metre |
| Age | Age of concrete in days |
| Concrete Compressive Strength | Target variable representing concrete strength in MPa |

### Dataset Summary

| Description | Value |
|---|---:|
| Original records | 1,030 |
| Columns | 9 |
| Independent features | 8 |
| Target variables | 1 |
| Duplicate records detected and removed | 25 |
| Records after duplicate removal | 1,005 |
| Missing values | 0 |

### Understanding the Target Variable

The target variable is:

`Concrete compressive strength(MPa, megapascals)`

It represents the compressive strength of concrete.

Since the target contains continuous numerical values rather than categories, this project is a **Regression problem**.

## 🛠️ Technologies and Libraries Used

| Technology / Library | Purpose |
|---|---|
| Python | Programming language |
| Jupyter Notebook | Development environment |
| Pandas | Data loading, cleaning, and manipulation |
| NumPy | Numerical calculations |
| Matplotlib | Data visualization |
| Seaborn | Statistical data visualization |
| Scikit-learn | Machine Learning algorithms and preprocessing |

## 🧠 Machine Learning Concepts Used

### 1. Supervised Learning

Supervised Learning is a Machine Learning approach in which a model learns from labeled data.

In this project, the dataset contains input features (concrete ingredients and age) along with their corresponding compressive strength values.

The model learns the relationship between these inputs and the known target values.

### 2. Regression

Regression is a supervised learning technique used to predict continuous numerical values.

Examples include:

- House price prediction
- Salary prediction
- Temperature prediction
- Concrete strength prediction

This project uses regression because concrete compressive strength is a continuous numerical value measured in MPa.

### 3. K-Nearest Neighbors (KNN) Regression

K-Nearest Neighbors Regression is a supervised Machine Learning algorithm that predicts a continuous numerical value based on the target values of its nearest training observations.

Unlike KNN Classification, which uses majority voting to predict a category, KNN Regression generally calculates the average target value of the nearest neighbors.

### How KNN Regression Works

1. Select the number of neighbors (K).
2. Calculate the distance between the new observation and training observations.
3. Identify the K nearest neighbors.
4. Collect the target values of those neighbors.
5. Calculate their average.
6. Return the average as the predicted numerical value.

**K value used in this project:** 5

### Why KNN Regression Was Selected

- It is simple and beginner-friendly.
- It is suitable for numerical prediction problems.
- It uses similarity between observations.
- It is easy to implement using Scikit-learn.
- It helps understand distance-based Machine Learning algorithms.

### Why Not KNN Classification?

KNN Classification predicts categorical labels, such as genuine or forged.

KNN Regression predicts continuous numerical values, such as concrete strength.

Since this project's target is a numerical measurement in MPa, KNN Regression is appropriate.

## 🔄 End-to-End Project Workflow

The project follows these steps:

1. Import required libraries.
2. Load the dataset.
3. Understand the dataset structure.
4. Check rows, columns, and data types.
5. Generate descriptive statistics.
6. Check missing values.
7. Identify and remove duplicate records.
8. Perform Exploratory Data Analysis.
9. Visualize feature distributions and relationships.
10. Separate independent and dependent variables.
11. Split data into training and testing sets.
12. Apply feature scaling using StandardScaler.
13. Build the KNN Regression model.
14. Train the model.
15. Generate predictions.
16. Evaluate the model using regression metrics.
17. Compare different distance metrics.
18. Identify the best-performing distance metric.
19. Predict concrete strength for a new, unseen observation.

## 📊 Exploratory Data Analysis (EDA)

Exploratory Data Analysis is the process of understanding a dataset before building a Machine Learning model.

EDA helps identify patterns, distributions, relationships, unusual observations, and data-quality issues.

### EDA Operations Performed

**1. Display the first five records**

```python
df.head()
```

Displays the first five rows of the dataset to understand its structure and sample values.

**2. Check dataset dimensions**

```python
df.shape
```

Returns the number of rows and columns.

**3. Display column names**

```python
df.columns.tolist()
```

Returns all column names in a list.

**4. Understand dataset information**

```python
df.info()
```

Displays column names, non-null counts, data types, and memory usage.

**5. Generate descriptive statistics**

```python
df.describe()
```

Provides statistical information such as:

- Count
- Mean
- Standard deviation
- Minimum
- 25th percentile
- Median (50th percentile)
- 75th percentile
- Maximum

**6. Check missing values**

```python
df.isnull().sum()
```

Identifies the number of missing values in each column.

**7. Check duplicate records**

```python
df.duplicated().sum()
```

Identifies the number of duplicate rows.

**8. Remove duplicate records**

```python
df.drop_duplicates(inplace=True)
```

Removes duplicate rows from the dataset.

In this project, 25 duplicate records were removed.

**9. Analyze feature distributions**

Histograms and distribution plots are used to understand the distribution of numerical features.

**10. Analyze relationships between features**

Scatter plots and correlation heatmaps help understand the relationships between concrete ingredients, age, and compressive strength.

**11. Visualize the target variable**

The distribution of concrete compressive strength is examined to understand how the target values are spread across the dataset.

## 🧹 Data Preprocessing

Data preprocessing prepares the dataset for Machine Learning.

The following operations were performed:

- Loaded the Excel dataset.
- Inspected the dataset dimensions and data types.
- Checked for missing values.
- Identified duplicate records.
- Removed 25 duplicate records.
- Retained the eight numerical input features.
- Selected concrete compressive strength as the target variable.

After duplicate removal, the dataset contained **1,005 records and 9 columns**.

## 🎯 Feature Selection

Feature selection involves identifying the independent variables and the dependent variable.

### Independent Variables (X)

The following eight features are used as model inputs:

1. Cement
2. Blast Furnace Slag
3. Fly Ash
4. Water
5. Superplasticizer
6. Coarse Aggregate
7. Fine Aggregate
8. Age

### Dependent Variable (y)

`Concrete compressive strength(MPa, megapascals)`

The model uses the eight independent features to predict the concrete compressive strength.

## ✂️ Train-Test Split

The dataset is divided into two parts:

- **Training data:** Used to train the Machine Learning model.
- **Testing data:** Used to evaluate how well the model predicts unseen observations.

The notebook uses Scikit-learn's `train_test_split()` function.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

### Parameters Explained

| Parameter | Purpose |
|---|---|
| X | Independent features |
| y | Target variable |
| test_size=0.2 | Allocates 20% of the data for testing |
| random_state=42 | Makes the split reproducible |

An 80:20 split means that 80% of the records are used for training and 20% for testing.

## 📏 Feature Scaling Using StandardScaler

Feature scaling is an important preprocessing step for distance-based algorithms such as KNN.

The eight input features have different numerical ranges.

For example:

- Cement values are measured in hundreds of kilograms.
- Superplasticizer values may be much smaller.
- Age is measured in days.

Without scaling, features with larger numerical ranges may dominate distance calculations.

### StandardScaler

StandardScaler standardizes numerical features by removing the mean and scaling them to unit variance.

The formula is:

\[
Z = \frac{X-\mu}{\sigma}
\]

Where:

- X = Original feature value
- μ = Mean of the feature
- σ = Standard deviation
- Z = Standardized feature value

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
| `StandardScaler()` | Creates the feature scaling object |
| `fit_transform()` | Learns training statistics and scales training data |
| `transform()` | Scales testing data using the training statistics |

**Why use `fit_transform()` on training data and `transform()` on testing data?**

The scaler must learn the mean and standard deviation from the training data only.

The same learned statistics are then applied to the testing data. This prevents information from the testing dataset from influencing preprocessing.

## 🤖 Model Building – KNN Regression

The KNN Regression algorithm is implemented using Scikit-learn.

### Import KNN Regressor

```python
from sklearn.neighbors import KNeighborsRegressor
```

### Create the Model

```python
knn_model = KNeighborsRegressor(
    n_neighbors=5,
    metric='minkowski'
)
```

### Parameters Explained

| Parameter | Purpose |
|---|---|
| `n_neighbors=5` | Uses the five nearest neighbors |
| `metric='minkowski'` | Uses the Minkowski distance metric |

### Train the Model

```python
knn_model.fit(X_train_scaled, y_train)
```

The `fit()` method prepares the KNN model using the training features and corresponding target values.

KNN is often described as a lazy learning algorithm because it stores the training observations and performs distance calculations when predictions are requested.

### Make Predictions

```python
y_pred = knn_model.predict(X_test_scaled)
```

The `predict()` method generates predicted concrete strength values for the testing dataset.

## 📈 Model Evaluation

Model evaluation measures how accurately the regression model predicts continuous numerical values.

Unlike classification, regression evaluation focuses on the difference between actual and predicted values.

This project uses four evaluation metrics:

1. Mean Absolute Error (MAE)
2. Mean Squared Error (MSE)
3. Root Mean Squared Error (RMSE)
4. R² Score

### 1. Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted values.

\[
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
\]

**Interpretation:** Lower MAE indicates smaller average prediction errors.

### 2. Mean Squared Error (MSE)

MSE calculates the average of squared differences between actual and predicted values.

\[
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2
\]

**Interpretation:** Lower MSE indicates better predictions. Squaring gives larger errors more influence.

### 3. Root Mean Squared Error (RMSE)

RMSE is the square root of MSE.

\[
RMSE = \sqrt{MSE}
\]

**Interpretation:** Lower RMSE indicates better prediction performance. It is expressed in the same unit as the target variable, MPa.

### 4. R² Score

R² measures how much of the variation in the target variable is explained by the model.

\[
R^2 = 1-\frac{SS_{res}}{SS_{tot}}
\]

**Interpretation:**

- R² = 1: Perfect prediction.
- R² = 0: No improvement over predicting the target mean.
- R² below 0: Worse than predicting the target mean on the evaluated data.

### Functions Used for Evaluation

```python
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
```

| Function | Purpose |
|---|---|
| `mean_absolute_error()` | Calculates MAE |
| `mean_squared_error()` | Calculates MSE |
| `np.sqrt()` | Calculates RMSE from MSE |
| `r2_score()` | Calculates the R² score |
| `round()` | Rounds numerical values for display |

### Model Performance

<details>
<summary><strong>Click to view the KNN Regression evaluation results</strong></summary>

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 7.1005 |
| Mean Squared Error (MSE) | 83.9194 |
| Root Mean Squared Error (RMSE) | 9.1608 |
| R² Score | 0.7187 |

**Interpretation:**

- The MAE of 7.1005 means the average absolute prediction error is approximately 7.10 MPa.
- The RMSE of 9.1608 MPa indicates the scale of prediction errors, with larger errors receiving greater weight.
- The R² score of 0.7187 indicates that the model explains approximately 71.87% of the target variation on the evaluated test split.

</details>

## 📐 Distance Metric Comparison

KNN uses distance calculations to identify the nearest observations.

Different distance metrics can produce different neighbors and therefore different predictions.

In this project, three distance metrics were compared:

1. Minkowski
2. Manhattan
3. Chebyshev

### 1. Minkowski Distance

Minkowski is a generalized distance metric.

It can represent different distance calculations depending on the parameter p.

It is the default distance metric used by the KNN model in this project.

### 2. Manhattan Distance

Manhattan distance calculates the sum of the absolute differences between corresponding features.

It is also known as City Block Distance.

### 3. Chebyshev Distance

Chebyshev distance calculates the maximum absolute difference between corresponding feature values.

### Comparison Criteria

The distance metrics were compared using:

- MAE
- MSE
- RMSE
- R² Score

For MAE, MSE, and RMSE, lower values indicate better performance.

For R², a higher value indicates better performance.

### Best Distance Metric

The notebook identifies **Minkowski** as the best-performing distance metric based on the lowest MAE.

| Metric | Best Result |
|---|---:|
| Best Distance Metric | Minkowski |
| MAE | 7.1005 |
| MSE | 83.9194 |
| RMSE | 9.1608 |
| R² Score | 0.7187 |

The notebook also visualizes the comparison using bar plots for MAE, RMSE, and R² Score.

## 🔍 Prediction on New / Unseen Data

After training and evaluating the model, a new concrete mixture was created to test the model on an unseen observation.

The example input contains eight numerical features.

### New Concrete Composition

| Feature | Input Value |
|---|---:|
| Cement | 300 |
| Blast Furnace Slag | 100 |
| Fly Ash | 50 |
| Water | 180 |
| Superplasticizer | 8 |
| Coarse Aggregate | 1,000 |
| Fine Aggregate | 700 |
| Age | 28 days |

The new input data is transformed using the already fitted StandardScaler.

```python
new_data_scaled = scaler.transform(new_data)
```

The trained KNN model is then used to make a prediction.

```python
new_prediction = knn_model.predict(new_data_scaled)
```

<details>
<summary><strong>Click to view the prediction result</strong></summary>

<badge color="success">Prediction completed</badge>

**Predicted Concrete Compressive Strength: 44.12 MPa**

This is the model's predicted value for the illustrative input composition. It is not a verified laboratory measurement or a recommended concrete formulation.

</details>

## 📌 Important Python Functions and Methods Used

| Function / Method | Explanation |
|---|---|
| `pd.read_excel()` | Loads an Excel dataset into a Pandas DataFrame |
| `df.head()` | Displays the first five records |
| `df.shape` | Returns the number of rows and columns |
| `df.columns` | Returns the column names |
| `df.columns.tolist()` | Converts column names into a list |
| `df.info()` | Displays dataset structure and data types |
| `df.describe()` | Generates descriptive statistics |
| `df.isnull()` | Identifies missing values |
| `df.sum()` | Calculates the sum of values |
| `df.duplicated()` | Identifies duplicate rows |
| `df.drop_duplicates()` | Removes duplicate records |
| `df.corr()` | Calculates correlations between numerical columns |
| `sns.histplot()` | Creates a histogram |
| `sns.scatterplot()` | Creates a scatter plot |
| `sns.heatmap()` | Visualizes a matrix such as a correlation matrix |
| `sns.barplot()` | Creates a bar plot |
| `plt.subplots()` | Creates a figure and multiple axes |
| `plt.tight_layout()` | Adjusts spacing between plot elements |
| `plt.show()` | Displays the visualization |
| `train_test_split()` | Divides data into training and testing sets |
| `StandardScaler()` | Standardizes numerical features |
| `fit_transform()` | Learns and applies scaling |
| `transform()` | Applies previously learned scaling |
| `KNeighborsRegressor()` | Creates the KNN regression model |
| `fit()` | Fits the model using training data |
| `predict()` | Generates numerical predictions |
| `mean_absolute_error()` | Calculates MAE |
| `mean_squared_error()` | Calculates MSE |
| `np.sqrt()` | Calculates square root |
| `r2_score()` | Calculates R² |
| `idxmin()` | Returns the index of the minimum value |
| `round()` | Rounds numerical values |

## 💡 Key Learnings

Through this project, I learned:

- The difference between supervised learning and unsupervised learning.
- The difference between classification and regression.
- How KNN Regression predicts continuous numerical values.
- How to load and inspect Excel datasets using Pandas.
- How to identify and remove duplicate records.
- How to perform Exploratory Data Analysis.
- How to understand feature distributions and correlations.
- How to separate independent variables and the target variable.
- How to split data into training and testing sets.
- Why feature scaling is important for distance-based algorithms.
- How to implement KNN Regression using Scikit-learn.
- How to evaluate regression models using MAE, MSE, RMSE, and R².
- How different distance metrics affect KNN predictions.
- How to identify the best-performing distance metric.
- How to predict a continuous value for new, unseen data.

## 🚀 Future Improvements

The project can be improved further by:

1. Experimenting with different K values.
2. Applying cross-validation for more reliable evaluation.
3. Performing hyperparameter tuning.
4. Comparing KNN Regression with Linear Regression, Decision Tree Regression, and Random Forest Regression.
5. Experimenting with other scaling techniques.
6. Analyzing the effect of outliers on prediction performance.
7. Evaluating the model on an independent dataset.
8. Deploying the trained model using Streamlit or Flask.
9. Building an interactive application where users can enter concrete mixture values and obtain predicted compressive strength.

## 📁 Project Structure

```text
Task 2/
│
├── KNN Task2.ipynb
│
├── Concrete_Data.xls
│
└── README.md
```

*This illustrates the main notebook, dataset, and README files used in the project. Keep the actual filenames and folder structure consistent with your GitHub repository.*

## ▶️ How to Run This Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module.git
```

### Step 2: Navigate to the Project Folder

```text
KNN/Tasks/Task 2/
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xlrd jupyter
```

### Step 4: Open Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Run the Notebook

Open `KNN Task2.ipynb` and execute the cells sequentially.

Make sure `Concrete_Data.xls` is available in the expected location before running the notebook.

## 🏁 Conclusion

In this project, I successfully implemented the **K-Nearest Neighbors (KNN) Regression algorithm** to predict concrete compressive strength using the Concrete Compressive Strength dataset.

The original dataset contained 1,030 records, eight independent numerical features, and one continuous target variable. During preprocessing, I identified and removed 25 duplicate records.

I performed Exploratory Data Analysis, separated the input features and target variable, split the data into training and testing sets, and applied StandardScaler for feature scaling.

I trained the KNN Regression model using five nearest neighbors and evaluated its performance using MAE, MSE, RMSE, and R² Score.

The model achieved:

- **MAE:** 7.1005
- **MSE:** 83.9194
- **RMSE:** 9.1608
- **R² Score:** 0.7187

I also compared Minkowski, Manhattan, and Chebyshev distance metrics. Minkowski was identified as the best-performing metric based on the lowest MAE.

Finally, I tested the model with a new concrete composition and obtained a predicted compressive strength of **44.12 MPa**.

Overall, this project strengthened my understanding of regression, distance-based learning, feature scaling, model evaluation, and numerical prediction using Python and Scikit-learn.

---

## 👩‍💻 Author

**Bhuvaneshwari Rebba**

Machine Learning | Data Analytics | Python | Artificial Intelligence

🔗 **GitHub Profile:**  
https://github.com/Bhuvaneshwari244

🔗 **Project Repository:**  
https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module

📂 **Task 02 – KNN Regression:**  
https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module/tree/main/KNN/Tasks/Task%202

## 🙏 Acknowledgement

I would like to express my sincere gratitude to **Innomatics Research Labs** for providing the opportunity to learn and implement Machine Learning concepts through practical assignments.

Special thanks to my trainers, mentors, and the entire team for their continuous guidance, support, encouragement, and valuable feedback throughout my learning journey.

---

<p align="center">
  ⭐ If you find this project useful, feel free to explore the repository and share your feedback!
</p>
