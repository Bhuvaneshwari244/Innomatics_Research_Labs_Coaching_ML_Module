# 🏡 California Housing Price Prediction Using Linear Regression

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Linear%20Regression-orange" />
  <img src="https://img.shields.io/badge/Scikit--learn-ML-yellow?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Pandas-Data%20Analysis-purple?logo=pandas" />
  <img src="https://img.shields.io/badge/Gradio-Interactive%20App-orange?logo=gradio" />
  <img src="https://img.shields.io/badge/Project-Completed-success" />
</p>

## 📌 Project Overview

This project focuses on predicting median house values using **Linear Regression**, a supervised machine learning algorithm.

The California Housing dataset from Scikit-learn is used to understand how different housing-related features, such as median income, house age, average rooms, population, and geographical location, influence median house values.

The project follows an end-to-end machine learning workflow, starting from data collection and exploratory data analysis (EDA) to preprocessing, model training, evaluation, model saving, and interactive prediction using Gradio.

## 🎯 Problem Statement

The objective of this project is to develop a machine learning model that predicts the median house value based on eight input features.

By analyzing historical housing data, the model learns the relationship between independent variables and the target variable to estimate house values for unseen data.

**Business Objective:**
- Understand the factors influencing house prices.
- Identify relationships between housing features and median house values.
- Build a regression model for continuous numerical prediction.
- Provide an interactive interface for making house price predictions.

## 🛠️ Technologies, Languages & Techniques

### Programming Language
- **Python**

### Libraries & Frameworks
- **Pandas** – Data manipulation and analysis.
- **NumPy** – Numerical computations.
- **Matplotlib** – Data visualization.
- **Seaborn** – Statistical visualization.
- **Scikit-learn** – Machine learning model development and evaluation.
- **Joblib** – Saving and loading trained machine learning objects.
- **Gradio** – Building an interactive prediction interface.

### Tools
- Jupyter Notebook
- Git & GitHub

### Machine Learning Techniques
- Supervised Machine Learning
- Regression Analysis
- Linear Regression
- Exploratory Data Analysis (EDA)
- Correlation Analysis
- Feature Engineering and Selection
- Train-Test Split
- Feature Scaling using StandardScaler
- Model Evaluation
- Residual Analysis
- Model Persistence
- Interactive Model Deployment using Gradio

## 📂 Dataset Information

**Dataset:** California Housing Dataset

**Source:** `sklearn.datasets.fetch_california_housing`

The dataset contains information about housing districts in California.

| Dataset Details | Description |
|---|---|
| Total Records | 20,640 |
| Total Columns | 9 |
| Input Features | 8 |
| Target Variable | 1 |
| Missing Values | 0 |
| Duplicate Records | 0 |

### 📊 Input Features

| Feature | Description |
|---|---|
| MedInc | Median income in the block group |
| HouseAge | Median house age |
| AveRooms | Average number of rooms |
| AveBedrms | Average number of bedrooms |
| Population | Block group population |
| AveOccup | Average household occupancy |
| Latitude | Geographical latitude |
| Longitude | Geographical longitude |

**Target Variable: `MedHouseVal`**

Represents the median house value in units of $100,000.

For example, a target value of 2.0 represents approximately $200,000.

## ⚙️ Project Workflow

### 1. Import Libraries and Load Dataset
- Imported the required Python libraries.
- Loaded the California Housing dataset using Scikit-learn.
- Converted the dataset into a Pandas DataFrame.
- Added the target variable `MedHouseVal`.

### 2. Dataset Overview
- Checked dataset dimensions using `shape`.
- Examined column names and data types.
- Used `info()` to understand dataset structure.
- Used `describe()` to generate statistical summaries.

### 3. Exploratory Data Analysis (EDA)
- Checked missing values using `isnull()`.
- Checked duplicate records using `duplicated()`.
- Examined the target variable distribution.
- Understood the statistical characteristics of the dataset.

### 4. Target Variable Distribution
- Used a histogram to understand the distribution of median house values.
- Used a boxplot to identify the spread and potential outliers.

### 5. Correlation Analysis
- Generated a correlation matrix using `corr()`.
- Visualized relationships using a Seaborn heatmap.
- Identified the relationship between input features and the target variable.

### 6. Feature vs Target Visualization
- Used scatter plots to analyze relationships between selected input features and `MedHouseVal`.
- Examined features such as median income, house age, average rooms, and population.

### 7. Data Preprocessing
- Verified missing values.
- Removed duplicate records if present.
- Identified categorical columns.
- Verified the final dataset shape.

### 8. Feature and Target Separation
Separated the dataset into:

- **X:** Eight independent input features.
- **y:** One dependent target variable, `MedHouseVal`.

### 9. Train-Test Split
Used `train_test_split()` to divide the dataset:

- Training Data: 80%
- Testing Data: 20%
- Random State: 42

The training dataset contains 16,512 records, while the testing dataset contains 4,128 records.

### 10. Feature Scaling
Applied `StandardScaler` to standardize the input features.

- Fitted the scaler using training data.
- Transformed training data.
- Transformed testing data using the same fitted scaler.

This ensures that the testing data does not influence the scaling parameters.

### 11. Model Building – Linear Regression
- Imported `LinearRegression` from Scikit-learn.
- Created a Linear Regression model.
- Trained the model using `fit()`.

The algorithm learns the relationship between input features and the continuous target variable.

### 12. Model Prediction
Used the trained model's `predict()` method to estimate median house values for the testing dataset.

### 13. Actual vs Predicted Values
Created a comparison DataFrame containing:
- Actual house values.
- Predicted house values.
- Difference between actual and predicted values.

### 14. Model Evaluation
Evaluated model performance using four regression metrics:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### 15. Model Coefficients and Intercept
Analyzed the model coefficients to understand the contribution of each standardized feature to the prediction.

Also examined the intercept of the trained model.

### 16. Actual vs Predicted Visualization
Created a scatter plot to compare actual and predicted house values.

A diagonal reference line represents perfect predictions.

### 17. Residual Analysis
Calculated residuals as the difference between actual and predicted values.

Used a residual plot to examine prediction errors and understand model performance.

### 18. Prediction on New / Unseen Data
Provided a new housing record with eight input features.

Applied the previously fitted scaler and predicted the median house value using the trained model.

### 19. Model Saving
Used Joblib to save the trained model and scaler:

- `linear_regression_model.pkl`
- `linear_regression_scaler.pkl`

### 20. Gradio Deployment
Developed an interactive application using Gradio.

The application:
- Accepts eight housing-related input values.
- Applies the saved StandardScaler.
- Loads the trained Linear Regression model.
- Predicts the median house value.
- Displays the estimated price in US dollars.

The Gradio application runs locally with `share=False`.

## 📈 Model Performance

The Linear Regression model was evaluated on the testing dataset.

| Evaluation Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | 0.5332 |
| Mean Squared Error (MSE) | 0.5559 |
| Root Mean Squared Error (RMSE) | 0.7456 |
| R² Score | 0.5758 |

### Understanding the Results

- **MAE:** Measures the average absolute difference between actual and predicted values.
- **MSE:** Measures the average squared prediction error.
- **RMSE:** Represents prediction error in the same unit as the target variable.
- **R² Score:** Indicates how much variation in the target variable is explained by the model.

The model achieved an R² score of approximately **57.58%**, indicating moderate explanatory performance on the test dataset.

## 🖥️ Interactive Application

The project includes a Gradio interface for interactive house price prediction.

**Application Features:**
- Median Income
- House Age
- Average Rooms
- Average Bedrooms
- Population
- Average Occupancy
- Latitude
- Longitude

Users can enter the housing details and receive an estimated median house price.

## 📁 Project Structure

```text
Linear Regression/
│
└── Linear Regression/
    │
    ├── Linear_Regression.ipynb
    │
    ├── linear_regression_model.pkl
    │
    └── linear_regression_scaler.pkl
```

*Note: The saved model and scaler files are generated when the corresponding notebook cells are executed.*

## ▶️ How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Innomatics_Research_Labs_Coaching_ML_Module
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib gradio
```

### Step 4: Open Jupyter Notebook

```bash
jupyter notebook
```

### Step 5: Open the Notebook

Navigate to:

`Linear Regression/Linear Regression/Linear_Regression.ipynb`

Run the notebook cells sequentially to execute the complete machine learning workflow.

### Step 6: Launch the Gradio Application

Execute the Gradio deployment cells at the end of the notebook.

The application will run locally at:

`http://127.0.0.1:7860`

## 💡 Key Learnings

Through this project, I gained practical experience in:

- Understanding supervised machine learning and regression problems.
- Loading datasets using Scikit-learn.
- Performing data exploration and statistical analysis.
- Visualizing data using Matplotlib and Seaborn.
- Understanding correlation between variables.
- Preparing data for machine learning.
- Splitting datasets into training and testing sets.
- Applying feature scaling using StandardScaler.
- Building and training a Linear Regression model.
- Evaluating regression models using performance metrics.
- Understanding coefficients, intercept, and residuals.
- Making predictions on unseen data.
- Saving and loading models using Joblib.
- Creating an interactive machine learning application using Gradio.

## 🔮 Future Improvements

- Experiment with Ridge and Lasso Regression.
- Perform feature selection and engineering.
- Compare Linear Regression with other regression algorithms.
- Explore hyperparameter optimization where applicable.
- Improve prediction performance through additional analysis.
- Deploy the application publicly.

## 🏁 Conclusion

Successfully developed an end-to-end **California Housing Price Prediction** project using Linear Regression.

The project covers the complete machine learning lifecycle, including dataset loading, exploratory data analysis, preprocessing, feature scaling, model training, evaluation, prediction, model persistence, and interactive application development.

This project strengthened my understanding of regression algorithms and practical machine learning implementation using Python and Scikit-learn.

## 👩‍💻 Author

**Bhuvaneshwari Rebba**

- GitHub: [Bhuvaneshwari244](https://github.com/Bhuvaneshwari244)
- Repository: [Innomatics Research Labs – Coaching ML Module](https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module)

---

⭐ If you find this project useful, feel free to explore the repository and share your feedback!

#MachineLearning #LinearRegression #Python #ScikitLearn #DataScience #CaliforniaHousing #RegressionAnalysis #EDA #Gradio #JupyterNotebook #InnomaticsResearchLabs
