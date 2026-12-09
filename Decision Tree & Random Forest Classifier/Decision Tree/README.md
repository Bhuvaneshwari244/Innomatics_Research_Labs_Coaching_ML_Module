# 🌳 Decision Tree Regressor – House Price Prediction

![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Decision%20Tree%20Regressor-blue)
![Python](https://img.shields.io/badge/Python-3.x-yellow)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![Status](https://img.shields.io/badge/Project-Completed-success)

## 📌 Project Overview 

This project implements a **Decision Tree Regression** model to predict house prices based on the property's square footage.

The project follows an end-to-end Machine Learning workflow, including data loading, data cleaning, exploratory data analysis, feature selection, train-test splitting, model training, cross-validation, evaluation, visualization, and prediction on new data.

The main objective is to understand how a Decision Tree Regressor learns patterns from numerical data and uses those patterns to predict continuous values.

## 🎯 Problem Statement

House prices depend on several factors, including property size, location, number of bedrooms, and other characteristics.

In this project, we use the **SquareFeet** feature to predict the **Price** of a house using a Decision Tree Regression algorithm.

This is a supervised Machine Learning problem because the dataset contains input features and their corresponding target values.

## 🛠️ Technologies & Libraries Used

| Technology / Library | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Model building and evaluation |
| Jupyter Notebook | Development environment |

## 📂 Dataset Information

**Dataset:** `housing_price_dataset.csv`

The original dataset contains **50,000 rows and 6 columns**.

| Column | Description |
|---|---|
| SquareFeet | Area of the house in square feet |
| Bedrooms | Number of bedrooms |
| Bathrooms | Number of bathrooms |
| Neighborhood | Location or neighborhood category |
| YearBuilt | Year the house was constructed |
| Price | House price (target variable) |

### Data Cleaning

- Checked the dataset shape, data types, missing values, and duplicate records.
- Identified invalid negative house prices.
- Removed 22 rows containing invalid negative prices.
- Final dataset contained **49,978 rows**.

### Feature Selection

For this assignment, only one input feature was selected:

- **Independent variable (X):** `SquareFeet`
- **Dependent variable (y):** `Price`

Although the dataset contains other columns, this experiment focuses on predicting house prices using square footage alone.

## 🔄 Machine Learning Workflow

1. **Import Libraries:** Imported the required Python libraries.
2. **Load Dataset:** Loaded the CSV dataset using Pandas.
3. **Data Understanding:** Examined the number of rows and columns, data types, and statistical information.
4. **Data Cleaning:** Removed records with invalid negative house prices.
5. **Exploratory Data Analysis:** Examined the relationship between square footage and house prices using visualizations.
6. **Feature Selection:** Selected `SquareFeet` as the input feature and `Price` as the target.
7. **Train-Test Split:** Divided the dataset into 80% training data and 20% testing data.
8. **Model Training:** Trained a Decision Tree Regressor.
9. **Hyperparameter Comparison:** Compared different tree depths using 5-fold cross-validation.
10. **Model Evaluation:** Evaluated the model using regression metrics.
11. **Visualization:** Plotted actual versus predicted prices and visualized the trained decision tree.
12. **New Prediction:** Predicted the house price for a property with 2,100 square feet.

## 🌳 Algorithm: Decision Tree Regressor

A Decision Tree Regressor is a supervised Machine Learning algorithm used to predict continuous numerical values.

It works by dividing the dataset into smaller groups based on feature conditions. Each split aims to reduce the prediction error within the resulting groups.

### Important Hyperparameter

**max_depth:** Controls the maximum depth of the decision tree.

Different values were tested to identify a suitable model:

| max_depth | Mean Cross-Validation R² |
|---:|---:|
| 2 | 0.524047 |
| 3 | 0.551420 |
| 5 | 0.559009 |
| 7 | 0.555684 |
| 10 | 0.548816 |

The best cross-validation score was obtained with **max_depth = 5**.

## 📊 Model Configuration

- Algorithm: `DecisionTreeRegressor`
- Selected maximum depth: `5`
- Train-test split: `80:20`
- Random state: `42`
- Cross-validation: 5-fold K-Fold

### Dataset Split

| Dataset | Number of Records |
|---|---:|
| Training data | 39,982 |
| Testing data | 9,996 |
| Total cleaned records | 49,978 |

## 📈 Model Evaluation

The model was evaluated using the following regression metrics:

| Metric | Result |
|---|---:|
| MAE | 39,844.64 |
| MSE | 2,484,062,198.31 |
| RMSE | 49,840.37 |
| R² Score | 0.5711 |

### Understanding the Metrics

- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted prices.
- **MSE (Mean Squared Error):** Measures the average squared prediction error.
- **RMSE (Root Mean Squared Error):** Represents prediction error in the same unit as the target variable.
- **R² Score:** Indicates how much variation in the target variable is explained by the model.

The model achieved an R² score of approximately **57.11%** on the test dataset.

## 🏡 New House Price Prediction

The trained model was used to predict the price of a house with:

- Square footage: `2100`

**Predicted house price:** Approximately `232,137.60`

This prediction is based only on the square footage feature.

## 📉 Visualizations

The notebook includes:

- Exploratory analysis of house square footage and prices.
- Actual vs. Predicted House Prices plot.
- Decision Tree visualization.

These visualizations help understand the relationship between the input feature and the model's predictions.

## 💡 Key Learnings

Through this project, I learned:

- How to implement a Decision Tree Regressor using Scikit-learn.
- How to load, inspect, and clean a dataset.
- How to identify invalid data and prepare it for Machine Learning.
- How to select independent and dependent variables.
- How to split data into training and testing sets.
- How to train and evaluate a regression model.
- How to use K-Fold cross-validation.
- How to compare hyperparameter values.
- How to interpret MAE, MSE, RMSE, and R².
- How to visualize a trained Decision Tree.
- How to make predictions on new data.

## 📁 Project Structure

```text
Decision Tree/
│
├── Task_1_Decision_Tree_Regressor.ipynb
├── housing_price_dataset.csv
└── README.md
```

*Update the filenames above if your uploaded notebook or dataset uses a different name.*

## 🚀 Conclusion

This project demonstrates the implementation of a Decision Tree Regressor for house price prediction using Python and Scikit-learn.

By experimenting with different tree depths and evaluating the model through cross-validation and regression metrics, I gained practical experience in building and assessing a supervised Machine Learning regression model.

**This project is part of my Machine Learning learning journey with Innomatics Research Labs.**

---

⭐ If you find this project useful, feel free to explore the repository and share your feedback!
