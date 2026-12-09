# 🤖 Machine Learning Portfolio | Innomatics Research Labs

<p align="center">
  <img src="https://img.shields.io/badge/Python-Programming-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Data%20Analysis-Pandas%20%7C%20NumPy-purple" />
  <img src="https://img.shields.io/badge/NLP-Text%20Analytics-green" />
  <img src="https://img.shields.io/badge/Computer%20Vision-OpenCV-red?logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/Deployment-Gradio%20%7C%20Streamlit-orange" />
</p>

## 🟦 1. About This Repository

Welcome to my **Machine Learning Portfolio**, a collection of hands-on assignments, practical implementations, and end-to-end Machine Learning projects developed during my training at **Innomatics Research Labs**. 

This repository documents my learning journey in Machine Learning, covering fundamental concepts, supervised learning algorithms, regression, classification, Natural Language Processing (NLP), and Computer Vision.

It demonstrates the complete Machine Learning workflow, from data collection and exploratory data analysis to preprocessing, feature engineering, model development, evaluation, and deployment.

The repository is designed to demonstrate both theoretical understanding and practical implementation of Machine Learning techniques using Python. 

## 🧠 2. Introduction to Machine Learning

### What is Machine Learning?

**Machine Learning (ML)** is a branch of Artificial Intelligence (AI) that enables computers to learn patterns from data and make predictions or decisions without being explicitly programmed for every individual task.

Instead of writing fixed rules for every situation, we train a Machine Learning model using historical data so that it can identify patterns and apply what it has learned to new data.

**Example:**

Consider a house price prediction system.

- Input: Location, area, number of bedrooms, and house age.
- Training: The model learns relationships between these features and historical house prices.
- Output: Predicted house price for a new property.

### How Does Machine Learning Work?

1. Collect relevant data.
2. Understand and analyze the data.
3. Clean and preprocess the dataset.
4. Select relevant features.
5. Choose a suitable algorithm.
6. Train the Machine Learning model.
7. Evaluate model performance.
8. Use the trained model to make predictions.

### Artificial Intelligence vs Machine Learning vs Deep Learning

| Concept | Explanation |
|---|---|
| Artificial Intelligence (AI) | A broad field focused on creating systems that perform tasks requiring human-like intelligence. |
| Machine Learning (ML) | A subset of AI that learns patterns from data. |
| Deep Learning (DL) | A subset of ML that uses multi-layered artificial neural networks. |

## 🟣 3. Types of Machine Learning

Machine Learning is broadly classified into four major types.

### 🔹 3.1 Supervised Learning

**Definition:** Supervised Learning is a type of Machine Learning in which a model is trained using labeled data. Each training example contains input features and a known target output.

The model learns the relationship between inputs and outputs and uses it to predict results for unseen data.

**Types of Supervised Learning:**

**A. Regression**

Regression is used to predict continuous numerical values.

Examples:
- House price prediction.
- Salary prediction.
- Sales forecasting.
- Temperature prediction.

Common algorithms:
- Linear Regression
- Multiple Linear Regression
- Polynomial Regression
- Decision Tree Regression
- Random Forest Regression
- KNN Regression

**B. Classification**

Classification is used to predict discrete categories or class labels.

Examples:
- Spam or Not Spam.
- Benign or Malignant.
- Loan Approved or Rejected.
- Fresh or Rotten Fruit.

Common algorithms:
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

### 🔹 3.2 Unsupervised Learning

**Definition:** Unsupervised Learning is a type of Machine Learning in which models learn patterns and structures from unlabeled data without predefined target outputs.

**Major Techniques:**

| Technique | Explanation | Algorithms |
|---|---|---|
| Clustering | Groups similar data points together. | K-Means, DBSCAN, Hierarchical Clustering |
| Dimensionality Reduction | Reduces the number of features while preserving useful information. | PCA |
| Association | Identifies relationships and frequent patterns. | Apriori, FP-Growth |

**Examples:**
- Customer segmentation.
- Product grouping.
- Market basket analysis.
- Anomaly detection.

### 🔹 3.3 Semi-Supervised Learning

**Definition:** Semi-Supervised Learning uses a combination of a small amount of labeled data and a larger amount of unlabeled data for model training.

**Example:** Image classification when only a small percentage of images have labels.

### 🔹 3.4 Reinforcement Learning

**Definition:** Reinforcement Learning is a learning approach in which an agent interacts with an environment and learns through rewards and penalties.

**Important Components:**
- Agent – The learner or decision-maker.
- Environment – The world in which the agent operates.
- Action – A decision taken by the agent.
- Reward – Feedback received after an action.
- Policy – A strategy for selecting actions.

**Examples:**
- Game-playing systems.
- Robotics.
- Autonomous navigation.

## 🟢 4. Important Machine Learning Concepts

### 🔹 4.1 Dataset

A dataset is a structured collection of information used for analysis and Machine Learning.

**Types of Data:**

- Numerical Data – Age, salary, price.
- Categorical Data – Gender, city, product type.
- Text Data – Reviews, comments, messages.
- Image Data – Photographs and scanned images.

### 🔹 4.2 Features and Target

**Features (Independent Variables):**

Input variables used by a model to make predictions.

Example: Area, bedrooms, and location in house price prediction.

**Target (Dependent Variable):**

The output variable that the model tries to predict.

Example: House price.

```python
X = df.drop('target', axis=1)
y = df['target']
```

### 🔹 4.3 Training Data and Testing Data

**Training Data:** Data used by the model to learn patterns.

**Testing Data:** Unseen data used to evaluate how well the trained model performs.

Common split ratios:
- 80% Training / 20% Testing
- 70% Training / 30% Testing

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### 🔹 4.4 Data Preprocessing

Data preprocessing is the process of cleaning and transforming raw data into a suitable format for Machine Learning.

**Important Techniques:**

| Technique | Purpose |
|---|---|
| Missing Value Treatment | Handles incomplete records. |
| Duplicate Removal | Removes repeated records. |
| Encoding | Converts categorical values into numerical values. |
| Feature Scaling | Brings numerical features to comparable scales. |
| Outlier Treatment | Identifies and handles unusual observations. |
| Data Type Conversion | Converts columns into appropriate data types. |

**Encoding Methods:**

- Label Encoding
- Ordinal Encoding
- One-Hot Encoding

**Feature Scaling Methods:**

- Standardization – Transforms features using mean and standard deviation.
- Normalization – Scales values into a specified range, commonly 0 to 1.

Example:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

### 🔹 4.5 Overfitting and Underfitting

**Overfitting:** A model learns training data too closely, including noise, and performs poorly on unseen data.

**Underfitting:** A model fails to learn important patterns from the training data and performs poorly on both training and testing data.

**Generalization:** The ability of a trained model to perform well on new, unseen data.

## 🟠 5. Machine Learning Algorithms

### 🔹 5.1 Linear Regression

**Definition:** Linear Regression is a supervised learning algorithm used to predict continuous numerical values by modeling a linear relationship between independent variables and a dependent variable.

**Types:**
- Simple Linear Regression – Uses one independent variable.
- Multiple Linear Regression – Uses two or more independent variables.

**Mathematical Formula:**

\[
y = mx + c
\]

For multiple features:

\[
y = b_0+b_1x_1+b_2x_2+\cdots+b_nx_n
\]

Where:
- \(y\) = Predicted output
- \(x\) = Input feature
- \(m\) = Slope
- \(c\) = Intercept
- \(b_i\) = Model coefficients

**Working Principle:**

The algorithm identifies the best-fitting line by minimizing the sum of squared differences between actual and predicted values.

**Common Methods:**
- Ordinary Least Squares (OLS)
- Gradient Descent

**Evaluation Metrics:**
- MAE
- MSE
- RMSE
- R² Score

### 🔹 5.2 Logistic Regression

**Definition:** Logistic Regression is a supervised learning algorithm used for classification problems. It estimates the probability that an observation belongs to a particular class.

Despite its name, it is primarily used for classification.

**Types:**
- Binary Logistic Regression
- Multinomial Logistic Regression
- Ordinal Logistic Regression

**Sigmoid Function:**

\[
\sigma(z)=\frac{1}{1+e^{-z}}
\]

The sigmoid function converts a numerical score into a probability between 0 and 1.

**Important Methods:**
- `fit()` – Trains the model.
- `predict()` – Predicts class labels.
- `predict_proba()` – Estimates class probabilities.

**Evaluation Metrics:**
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC

### 🔹 5.3 K-Nearest Neighbors (KNN)

**Definition:** K-Nearest Neighbors is a supervised learning algorithm that predicts the output of a new data point based on the nearest observations in the training dataset.

**Types:**
- KNN Classification
- KNN Regression

**Working Principle:**

1. Select the value of K.
2. Calculate distances between the new data point and training points.
3. Identify the K nearest neighbors.
4. For classification, select the majority class.
5. For regression, calculate the average of neighboring target values.

**Distance Metrics:**
- Euclidean Distance
- Manhattan Distance
- Minkowski Distance

**Important Parameters:**
- `n_neighbors`
- `weights`
- `metric`
- `p`

**Important Note:** Feature scaling is important for KNN because the algorithm relies on distance calculations.

### 🔹 5.4 Naive Bayes

**Definition:** Naive Bayes is a supervised probabilistic classification algorithm based on Bayes' Theorem. It assumes that features are conditionally independent given the class.

**Bayes' Theorem:**

\[
P(A|B)=\frac{P(B|A)P(A)}{P(B)}
\]

**Types:**
- Gaussian Naive Bayes – For continuous numerical features.
- Multinomial Naive Bayes – Commonly used for count-based text features.
- Bernoulli Naive Bayes – Suitable for binary features.

**Applications:**
- Sentiment Analysis
- Spam Detection
- Text Classification
- Document Categorization

### 🔹 5.5 Decision Tree

**Definition:** A Decision Tree is a supervised learning algorithm that makes predictions through a tree-like structure of decision rules.

**Important Components:**
- Root Node – Starting point.
- Decision Node – Represents a feature-based condition.
- Branch – Represents the outcome of a condition.
- Leaf Node – Represents the final prediction.

**Splitting Criteria:**
- Gini Impurity
- Entropy
- Information Gain

**Types:**
- Decision Tree Classifier
- Decision Tree Regressor

## 📊 6. Model Evaluation Techniques

Model evaluation helps determine how well a trained Machine Learning model performs on unseen data.

### 🔹 6.1 Regression Metrics

| Metric | Explanation |
|---|---|
| MAE | Average absolute difference between actual and predicted values. |
| MSE | Average squared prediction error. |
| RMSE | Square root of MSE, expressed in the target's units. |
| R² Score | Measures the proportion of target variance explained by the model. |

### 🔹 6.2 Classification Metrics

| Metric | Explanation |
|---|---|
| Accuracy | Proportion of correctly classified observations. |
| Precision | Proportion of positive predictions that are correct. |
| Recall | Proportion of actual positive cases correctly identified. |
| F1-Score | Harmonic mean of precision and recall. |
| Confusion Matrix | Summarizes correct and incorrect predictions. |
| ROC-AUC | Measures the model's ability to distinguish between classes across thresholds. |

**Confusion Matrix Components:**

- True Positive (TP)
- True Negative (TN)
- False Positive (FP)
- False Negative (FN)

**Important Formulas:**

\[
Accuracy=\frac{TP+TN}{TP+TN+FP+FN}
\]

\[
Precision=\frac{TP}{TP+FP}
\]

\[
Recall=\frac{TP}{TP+FN}
\]

\[
F1=2\times\frac{Precision\times Recall}{Precision+Recall}
\]

## 📁 7. Practical Project Portfolio

### 🟢 Project 01: Banknote Authentication – KNN Classification

**Objective:** Classify banknotes as authentic or counterfeit using numerical features.

**Algorithm:** K-Nearest Neighbors Classifier.

**Techniques & Methods:**
- Exploratory Data Analysis
- Data preprocessing
- Feature scaling
- Euclidean distance
- KNN classification
- Model evaluation

**Concepts Applied:**
- Supervised Learning
- Binary Classification
- Distance-Based Learning

### 🟢 Project 02: Concrete Compressive Strength – KNN Regression

**Objective:** Predict concrete compressive strength based on its composition and age-related features.

**Algorithm:** K-Nearest Neighbors Regressor.

**Techniques & Methods:**
- Data cleaning
- Duplicate removal
- Exploratory Data Analysis
- Feature scaling using StandardScaler
- KNN Regression
- Regression evaluation metrics

**Model Performance:**

| Metric | Result |
|---|---:|
| MAE | 7.1005 |
| RMSE | 9.1608 |
| R² Score | 0.7187 |

**Interpretation:** The model explains approximately 71.87% of the variation in the target values on the test dataset.

### 🟢 Project 03: Restaurant Review Sentiment Analysis – NLP

**Objective:** Classify restaurant reviews as positive or negative.

**Algorithm:** Naive Bayes.

**Techniques & Methods:**
- Text preprocessing
- Tokenization
- Stopword removal
- CountVectorizer
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Bernoulli Naive Bayes
- Model comparison
- Streamlit deployment

**Model Comparison:**

| Model | Accuracy |
|---|---:|
| Multinomial NB + CountVectorizer | 81% |
| Multinomial NB + TF-IDF | 79% |
| Bernoulli NB | 79.5% |

**Concepts Applied:**
- Natural Language Processing
- Text Classification
- Sentiment Analysis
- Probabilistic Classification

### 🟢 Project 04: Fresh vs Rotten Fruit Classification – Computer Vision

**Objective:** Classify fruit images into fresh and rotten categories.

**Algorithms:**
- K-Nearest Neighbors
- Decision Tree

**Techniques & Methods:**
- Image loading
- Image preprocessing
- OpenCV
- Feature extraction
- Image classification
- Model comparison

**Concepts Applied:**
- Computer Vision
- Image Processing
- Image Classification

### 🟢 Project 05: Loan Approval Prediction

**Objective:** Predict whether a loan application will be approved or rejected based on applicant information.

**Problem Type:** Classification.

**Techniques & Methods:**
- Data understanding
- Exploratory Data Analysis
- Missing value treatment
- Categorical encoding
- Feature engineering
- Train-test splitting
- Classification modeling
- Model evaluation

**Concepts Applied:**
- Binary Classification
- Predictive Analytics
- Data Preprocessing
- Feature Engineering

### 🟢 Project 06: California Housing Price Prediction – Linear Regression

**Objective:** Predict median house values in California based on housing and demographic features.

**Algorithm:** Linear Regression.

**Techniques & Methods:**
- Dataset exploration
- EDA
- Feature and target separation
- Train-test splitting
- Feature scaling
- Linear Regression
- Coefficient interpretation
- Prediction on new data

**Sample Prediction:**

| Description | Result |
|---|---:|
| Predicted Median House Value | 2.4011 |
| Unit | $100,000 |

**Concepts Applied:**
- Multiple Linear Regression
- Regression Coefficients
- Continuous Value Prediction
- Model Interpretation

### 🟢 Project 07: Breast Cancer Classification – Logistic Regression

**Objective:** Classify breast tumors as Malignant or Benign using diagnostic features.

**Algorithm:** Logistic Regression.

**Dataset:** Breast Cancer Wisconsin Dataset.

**Techniques & Methods:**
- Dataset loading
- Exploratory Data Analysis
- Feature and target separation
- Train-test splitting
- StandardScaler
- Logistic Regression
- `predict()`
- `predict_proba()`
- Classification evaluation
- Gradio-based interactive prediction

**Dataset Details:**

| Description | Value |
|---|---:|
| Total Samples | 569 |
| Total Features | 30 |
| Training Samples | 455 |
| Testing Samples | 114 |

**Deployment:** Gradio interactive application for entering diagnostic feature values and generating model predictions.

**Concepts Applied:**
- Binary Classification
- Sigmoid Function
- Probability Estimation
- Classification Prediction

*Note: This is an educational classification project, not a clinically validated diagnostic tool.*

## 🔄 8. End-to-End Machine Learning Workflow

The following workflow summarizes the stages involved in building a Machine Learning solution.

| Stage | Explanation |
|---|---|
| Problem Statement | Identify the real-world problem. |
| Objective | Define what the model should achieve. |
| Data Collection | Gather relevant data. |
| Data Ingestion | Import data into the working environment. |
| Data Understanding | Explore structure, statistics, and distributions. |
| EDA | Identify patterns, relationships, and anomalies. |
| Feature Engineering | Create, select, and transform useful features. |
| Input and Output Separation | Separate independent variables and target. |
| Train-Test Split | Divide data for training and evaluation. |
| Data Preprocessing | Clean, encode, and scale features. |
| Model Building | Select and train an appropriate algorithm. |
| Model Evaluation | Measure model performance. |
| Model Selection | Select a suitable model based on evaluation. |
| Model Saving | Save the trained model. |
| Model Loading | Load the saved model for predictions. |
| Deployment | Make the model accessible through an application. |
| Monitoring | Observe model performance after deployment. |

## 💻 9. Common Python Libraries & Their Uses

| Library | Purpose |
|---|---|
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine Learning algorithms and preprocessing |
| NLTK | Natural Language Processing |
| OpenCV | Computer Vision and image processing |
| Joblib | Model serialization |
| Gradio | Interactive Machine Learning applications |
| Streamlit | Data applications and dashboards |

## 🚀 10. How to Run This Repository

**Step 1: Clone the repository**

```bash
git clone https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module.git
```

**Step 2: Navigate to the folder**

```bash
cd Innomatics_Research_Labs_Coaching_ML_Module
```

**Step 3: Install commonly required libraries**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter nltk opencv-python gradio streamlit joblib
```

**Step 4: Launch Jupyter Notebook**

```bash
jupyter notebook
```

**Step 5:** Navigate to the required project folder and execute the notebook cells sequentially.

*Note: Individual projects may require additional dependencies or datasets.*

## 🎓 11. Skills & Learning Outcomes

Through this training and practical implementation, I have developed knowledge and experience in:

- Python Programming
- Artificial Intelligence and Machine Learning Fundamentals
- Supervised and Unsupervised Learning Concepts
- Regression and Classification
- Exploratory Data Analysis
- Data Cleaning and Preprocessing
- Feature Engineering
- Feature Scaling and Encoding
- Model Training and Evaluation
- Natural Language Processing
- Computer Vision
- Model Saving and Loading
- Interactive Application Development
- Machine Learning Deployment
- Git and GitHub

## 👩‍💻 12. About Me

**Bhuvaneshwari Rebba**

Aspiring Data Analyst | Machine Learning | Data Science | Python | SQL | Power BI

Machine Learning trainee at **Innomatics Research Labs**, building practical experience through hands-on assignments, algorithm implementations, and end-to-end projects.

🔗 **GitHub Profile:** [Bhuvaneshwari244](https://github.com/Bhuvaneshwari244)

🔗 **Machine Learning Repository:** [Innomatics Research Labs – ML Module](https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module)

---

<p align="center">
  ⭐ If you find this repository useful, feel free to explore and star it!
</p>

<p align="center">
  <b>Learn | Implement | Analyze | Build | Improve</b>
</p>

<p align="center">
  #MachineLearning #Python #DataScience #ArtificialIntelligence #ScikitLearn #NLP #ComputerVision #InnomaticsResearchLabs
</p>
