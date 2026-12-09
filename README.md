# 🤖 Machine Learning Portfolio | Innomatics Research Labs

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-Programming-3776AB?logo=python&logoColor=white](https://img.shields.io/badge/Python-Programming-3776AB?logo=python\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white](https://img.shields.io/badge/Machine%20Learning-Scikit--Learn-F7931E?logo=scikitlearn\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Data%20Analysis-Pandas%20%7C%20NumPy-150458?logo=pandas&logoColor=white](https://img.shields.io/badge/Data%20Analysis-Pandas%20%7C%20NumPy-150458?logo=pandas\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/NLP-Natural%20Language%20Processing-5A5A5A](https://img.shields.io/badge/NLP-Natural%20Language%20Processing-5A5A5A)" />   \<img src="[https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8?logo=opencv&logoColor=white](https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8?logo=opencv\&logoColor=white)" />   \<img src="[https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter\&logoColor=white)" /> \</p>

\<p align="center">   \<strong>Programming Language:\</strong> Python   \<br/>   \<strong>Libraries & Frameworks:\</strong> Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, NLTK, OpenCV, Streamlit, Gradio   \<br/>   \<strong>Techniques:\</strong> EDA, Data Cleaning, Feature Engineering, Encoding, Feature Scaling, Model Evaluation, NLP, Image Processing   \<br/>   \<strong>Methods:\</strong> Train-Test Split, Cross-Validation, Standardization, One-Hot Encoding, TF-IDF, CountVectorizer   \<br/>   \<strong>Algorithms:\</strong> Linear Regression, Logistic Regression, KNN, Naive Bayes, Decision Tree, Random Forest, SVM   \<br/>   \<strong>Development Environment:\</strong> Jupyter Notebook, Git, GitHub \</p>

---

## 🟦 1. About This Repository

Welcome to my Machine Learning Portfolio, a collection of hands-on assignments, classroom exercises, algorithm implementations, and practical Machine Learning projects completed during my training at **Innomatics Research Labs**.

This repository documents my learning journey in Machine Learning, starting from fundamental concepts and progressing towards practical implementation of supervised learning, regression, classification, Natural Language Processing (NLP), and Computer Vision.

It covers the complete Machine Learning workflow:

- Understanding business problems
- Dataset collection and loading
- Data understanding and exploratory data analysis
- Data cleaning and preprocessing
- Feature engineering and feature selection
- Model building and training
- Model evaluation and comparison
- Model saving and loading
- Interactive prediction applications

The repository also contains classroom notebooks, daily assignments, learning materials, datasets, project documentation, and practical exercises.

## 🧠 2. Introduction to Machine Learning

### What is Machine Learning?

Machine Learning (ML) is a branch of Artificial Intelligence that enables computers to learn patterns from data and make predictions or decisions without being explicitly programmed for every individual task.

Instead of writing fixed rules for every situation, we train a Machine Learning model using historical data so that it can identify patterns and apply what it has learned to new data.

**Example – House Price Prediction**

- Input: Location, area, number of bedrooms, and house age.
- Training: The model learns relationships between these features and historical house prices.
- Output: Predicted house price for a new property.

### How Does Machine Learning Work?

1. Collect relevant data.
2. Understand and analyze the dataset.
3. Clean and preprocess the data.
4. Select relevant features.
5. Choose a suitable algorithm.
6. Train the Machine Learning model.
7. Evaluate model performance.
8. Use the trained model to make predictions.

### Artificial Intelligence vs Machine Learning vs Deep Learning

| Concept                      | Explanation                                                                                     |
| ---------------------------- | ----------------------------------------------------------------------------------------------- |
| Artificial Intelligence (AI) | A broad field focused on creating systems that perform tasks requiring human-like intelligence. |
| Machine Learning (ML)        | A subset of AI that learns patterns from data.                                                  |
| Deep Learning (DL)           | A subset of ML that uses multi-layered artificial neural networks.                              |

## 🟣 3. Types of Machine Learning

Machine Learning is broadly classified into four major types.

### 3.1 Supervised Learning

Supervised Learning is a type of Machine Learning in which a model is trained using labeled data. Each training example contains input features and a known target output.

**A. Regression**

Regression is used to predict continuous numerical values.

Examples:

- House price prediction
- Salary prediction
- Sales forecasting
- Temperature prediction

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

- Spam or Not Spam
- Benign or Malignant
- Loan Approved or Rejected
- Fresh or Rotten Fruit
- News Category Classification

Common algorithms:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Naive Bayes
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)

### 3.2 Unsupervised Learning

Unsupervised Learning uses unlabeled data to discover hidden patterns and structures.

| Technique                | Purpose                           | Algorithms                               |
| ------------------------ | --------------------------------- | ---------------------------------------- |
| Clustering               | Groups similar data points        | K-Means, DBSCAN, Hierarchical Clustering |
| Dimensionality Reduction | Reduces the number of features    | PCA                                      |
| Association              | Identifies frequent relationships | Apriori, FP-Growth                       |

Examples:

- Customer segmentation
- Product grouping
- Market basket analysis
- Anomaly detection

### 3.3 Semi-Supervised Learning

Semi-Supervised Learning uses a combination of a small amount of labeled data and a larger amount of unlabeled data for model training.

Example: Image classification when only a small percentage of images have labels.

### 3.4 Reinforcement Learning

Reinforcement Learning is a learning approach in which an agent interacts with an environment and learns through rewards and penalties.

Important components:

- Agent – The learner or decision-maker.
- Environment – The world in which the agent operates.
- Action – A decision taken by the agent.
- Reward – Feedback received after an action.
- Policy – A strategy for selecting actions.

Examples:

- Game-playing systems
- Robotics
- Autonomous navigation

## 🟢 4. Important Machine Learning Concepts

### 4.1 Dataset

A dataset is a structured collection of information used for analysis and Machine Learning.

Types of data:

- Numerical Data – Age, salary, price.
- Categorical Data – Gender, city, product type.
- Text Data – Reviews, comments, messages.
- Image Data – Photographs and scanned images.

### 4.2 Features and Target

**Features (Independent Variables):** Input variables used by a model to make predictions.

**Target (Dependent Variable):** The output variable that the model tries to predict.

```python
X = df.drop('target', axis=1)
y = df['target']
```

### 4.3 Training Data and Testing Data

- Training Data: Data used by the model to learn patterns.
- Testing Data: Unseen data used to evaluate model performance.

Common split ratios:

- 80% Training / 20% Testing
- 70% Training / 30% Testing

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

### 4.4 Data Preprocessing

Data preprocessing is the process of cleaning and transforming raw data into a suitable format for Machine Learning.

| Technique               | Purpose                                            |
| ----------------------- | -------------------------------------------------- |
| Missing Value Treatment | Handles incomplete records.                        |
| Duplicate Removal       | Removes repeated records.                          |
| Encoding                | Converts categorical values into numerical values. |
| Feature Scaling         | Brings numerical features to comparable scales.    |
| Outlier Treatment       | Identifies and handles unusual observations.       |
| Data Type Conversion    | Converts columns into appropriate data types.      |

**Encoding Methods:**

- Label Encoding
- Ordinal Encoding
- One-Hot Encoding

**Feature Scaling Methods:**

- Standardization
- Normalization

Example:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

The scaler is fitted only on training data to avoid data leakage.

### 4.5 Overfitting and Underfitting

- Overfitting: A model learns training data too closely, including noise, and performs poorly on unseen data.
- Underfitting: A model fails to learn important patterns and performs poorly on both training and testing data.
- Generalization: The ability of a trained model to perform well on new, unseen data.

### 4.6 Important Data Analysis Terms

| Term             | Meaning                                                 |
| ---------------- | ------------------------------------------------------- |
| Rows             | Individual records or observations in a dataset.        |
| Columns          | Attributes or variables describing the records.         |
| Shape            | Number of rows and columns.                             |
| `head()`         | Displays the first five records by default.             |
| `tail()`         | Displays the last five records by default.              |
| `info()`         | Displays column names, data types, and non-null counts. |
| `describe()`     | Generates descriptive statistics.                       |
| `isnull()`       | Identifies missing values.                              |
| `duplicated()`   | Identifies duplicate records.                           |
| `value_counts()` | Counts unique values in a column.                       |
| Correlation      | Measures the relationship between numerical variables.  |

## 🟠 5. Machine Learning Algorithms

### 5.1 Linear Regression

Linear Regression is a supervised learning algorithm used to predict continuous numerical values by modeling a linear relationship between independent variables and a dependent variable.

**Types:**

- Simple Linear Regression – Uses one independent variable.
- Multiple Linear Regression – Uses two or more independent variables.

**Mathematical Formula:**

[
y = mx + c
]

For multiple features:

[
y = b_0+b_1x_1+b_2x_2+\cdots+b_nx_n
]

**Common Methods:**

- Ordinary Least Squares (OLS)
- Gradient Descent

**Evaluation Metrics:**

- MAE
- MSE
- RMSE
- R² Score

### 5.2 Logistic Regression

Logistic Regression is a supervised learning algorithm used for classification problems. It estimates the probability that an observation belongs to a particular class.

Despite its name, it is primarily used for classification.

**Types:**

- Binary Logistic Regression
- Multinomial Logistic Regression
- Ordinal Logistic Regression

**Sigmoid Function:**

[
\sigma(z)=\frac{1}{1+e^{-z}}
]

Important methods:

- `fit()` – Trains the model.
- `predict()` – Predicts class labels.
- `predict_proba()` – Estimates class probabilities.

### 5.3 K-Nearest Neighbors (KNN)

K-Nearest Neighbors is a supervised learning algorithm that predicts the output of a new data point based on the nearest observations in the training dataset.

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

Important parameters:

- `n_neighbors`
- `weights`
- `metric`
- `p`

Feature scaling is important for KNN because it relies on distance calculations.

### 5.4 Naive Bayes

Naive Bayes is a supervised probabilistic classification algorithm based on Bayes' Theorem. It assumes that features are conditionally independent given the class.

**Bayes' Theorem:**

[
P(A|B)=\frac{P(B|A)P(A)}{P(B)}
]

**Types:**

- Gaussian Naive Bayes
- Multinomial Naive Bayes
- Bernoulli Naive Bayes

Applications:

- Sentiment Analysis
- Spam Detection
- Text Classification
- Document Categorization

### 5.5 Decision Tree

A Decision Tree is a supervised learning algorithm that makes predictions through a tree-like structure of decision rules.

Important components:

- Root Node
- Decision Node
- Branch
- Leaf Node

Splitting criteria:

- Gini Impurity
- Entropy
- Information Gain

Types:

- Decision Tree Classifier
- Decision Tree Regressor

### 5.6 Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve prediction performance and reduce overfitting.

**Working Principle:**

1. Creates multiple random samples from the training dataset.
2. Builds multiple decision trees.
3. Each tree makes a prediction.
4. Classification uses majority voting.
5. Regression uses the average of predictions.

Important parameters:

- `n_estimators`
- `max_depth`
- `min_samples_split`
- `min_samples_leaf`
- `random_state`

### 5.7 Support Vector Machine (SVM)

Support Vector Machine is a supervised learning algorithm used for classification and regression.

It finds an optimal decision boundary, called a hyperplane, that separates different classes with the maximum possible margin.

Important concepts:

- Hyperplane
- Margin
- Support Vectors
- Kernel
- Linear Kernel
- Polynomial Kernel
- RBF Kernel

## 📊 6. Model Evaluation Techniques

Model evaluation helps determine how well a trained Machine Learning model performs on unseen data.

### 6.1 Regression Metrics

| Metric   | Explanation                                                        |
| -------- | ------------------------------------------------------------------ |
| MAE      | Average absolute difference between actual and predicted values.   |
| MSE      | Average squared prediction error.                                  |
| RMSE     | Square root of MSE, expressed in the target's units.               |
| R² Score | Measures the proportion of target variance explained by the model. |

### 6.2 Classification Metrics

| Metric           | Explanation                                                                    |
| ---------------- | ------------------------------------------------------------------------------ |
| Accuracy         | Proportion of correctly classified observations.                               |
| Precision        | Proportion of positive predictions that are correct.                           |
| Recall           | Proportion of actual positive cases correctly identified.                      |
| F1-Score         | Harmonic mean of precision and recall.                                         |
| Confusion Matrix | Summarizes correct and incorrect predictions.                                  |
| ROC-AUC          | Measures the model's ability to distinguish between classes across thresholds. |

**Confusion Matrix Components:**

- True Positive (TP)
- True Negative (TN)
- False Positive (FP)
- False Negative (FN)

## 📁 7. Practical Project Portfolio

This repository contains practical assignments and projects covering regression, classification, NLP, and Computer Vision.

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

**Concepts Applied:** Supervised Learning, Binary Classification, Distance-Based Learning.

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

| Metric   | Result |
| -------- | -----: |
| MAE      | 7.1005 |
| RMSE     | 9.1608 |
| R² Score | 0.7187 |

The model explains approximately 71.87% of the variation in the target values on the test dataset.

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

| Model                            | Accuracy |
| -------------------------------- | -------: |
| Multinomial NB + CountVectorizer |      81% |
| Multinomial NB + TF-IDF          |      79% |
| Bernoulli NB                     |    79.5% |

### 🟢 Project 04: Fresh vs Rotten Fruit Classification – Computer Vision

**Objective:** Classify fruit images into fresh and rotten categories.

**Algorithms:**

- K-Nearest Neighbors
- Decision Tree Classifier

**Techniques & Methods:**

- Image loading
- Image preprocessing using OpenCV
- Image resizing
- Image-to-numerical feature conversion
- Image labeling
- Training and validation split
- Model comparison
- Classification evaluation
- Saving the selected model

**Concepts Applied:** Computer Vision, Image Processing, Image Classification, Supervised Learning.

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

**Concepts Applied:** Binary Classification, Predictive Analytics, Data Preprocessing, Feature Engineering.

### 🟢 Project 06: California Housing Price Prediction – Linear Regression

**Objective:** Predict median house values in California based on housing and demographic features.

**Algorithm:** Linear Regression.

**Dataset:** California Housing Dataset.

**Dataset Details:**

- 20,640 records
- 8 input features
- 1 target variable (`MedHouseVal`)

**Techniques & Methods:**

- Dataset exploration
- EDA
- Feature and target separation
- Train-test splitting
- Feature scaling using StandardScaler
- Linear Regression
- Coefficient interpretation
- Prediction on new data

**Sample Prediction:**

| Description                  |   Result |
| ---------------------------- | -------: |
| Predicted Median House Value |   2.4011 |
| Unit                         | $100,000 |

### 🟢 Project 07: Breast Cancer Classification – Logistic Regression

**Objective:** Classify breast tumors as Malignant or Benign using diagnostic features.

**Algorithm:** Logistic Regression.

**Dataset:** Breast Cancer Wisconsin Dataset.

**Dataset Details:**

| Description      | Value |
| ---------------- | ----: |
| Total Samples    |   569 |
| Total Features   |    30 |
| Training Samples |   455 |
| Testing Samples  |   114 |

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

**Concepts Applied:** Binary Classification, Sigmoid Function, Probability Estimation, Classification Prediction.

*Note: This is an educational classification project, not a clinically validated diagnostic tool.*

### 🟢 Project 08: House Price Prediction – Decision Tree Regression

**Objective:** Predict house prices using a Decision Tree Regressor.

**Algorithm:** Decision Tree Regressor.

**Techniques & Methods:**

- Dataset loading
- Dataset shape and column inspection
- Data type analysis
- Missing value checking
- Duplicate checking
- Statistical analysis
- Invalid and negative price detection
- Data cleaning
- Exploratory Data Analysis
- Train-test splitting
- Decision Tree Regression
- Model evaluation
- Cross-validation

**Concepts Applied:** Regression, Tree-Based Learning, Data Cleaning, Model Validation.

### 🟢 Project 09: Iris Flower Classification – Random Forest

**Objective:** Predict the species of Iris flowers using their measurements.

**Algorithm:** Random Forest Classifier.

**Dataset:** Built-in Scikit-learn Iris Dataset.

**Dataset Details:**

- Total records: 150
- Input features: 4
- Target classes: 3
- Species: Setosa, Versicolor, Virginica
- Records per species: 50 each

**Techniques & Methods:**

- Dataset loading using `load_iris()`
- Pandas DataFrame creation
- Target class mapping
- Exploratory Data Analysis
- Statistical analysis
- Train-test splitting
- Stratified K-Fold Cross-Validation
- Random Forest Classifier
- Classification evaluation

**Concepts Applied:** Multi-Class Classification, Ensemble Learning, Decision Trees, Majority Voting.

### 🟢 Project 10: Spam Message Classification – NLP

**Objective:** Identify whether a text message is Spam or Ham (Not Spam).

**Problem Type:** Text Classification.

**Techniques & Methods:**

- Dataset loading
- Text data selection
- Column renaming
- Dataset inspection
- Text preprocessing
- Feature extraction
- Classification modeling
- Model evaluation

**Concepts Applied:** Natural Language Processing, Text Classification, Spam Detection.

### 🟢 Project 11: BBC News Article Classification – NLP

**Objective:** Automatically classify news articles into their respective categories based on their text content.

**Problem Statement:**

News articles are published every day across different domains. Manually categorizing a large number of articles is time-consuming and inefficient.

The objective is to develop an NLP-based Machine Learning model that automatically predicts the category of a news article.

**Dataset:** BBC News Article Dataset.

**Techniques & Methods:**

- Dataset loading using Pandas
- Latin-1 encoding for reading the dataset
- Dataset shape and column inspection
- Data type analysis
- Statistical summary
- Exploratory Data Analysis
- Missing value analysis
- Duplicate record analysis
- Category distribution analysis
- Article length analysis
- Text preprocessing
- Text feature extraction
- Classification modeling
- Model evaluation

**Concepts Applied:** Natural Language Processing, Text Classification, Multi-Class Classification, Feature Extraction.

### 🟢 Project 12: Telco Customer Churn – Risk & Reason Categorization

**Objective:** Analyze customer churn patterns and build a Machine Learning pipeline to predict customer churn and identify important churn risk factors.

**Business Problem:**

Telecommunication companies need to identify customers who may leave their services. Predicting churn and understanding the factors associated with it can help businesses design better customer-retention strategies.

**Dataset:** IBM Sample Telco Customer Churn Dataset.

**Techniques & Methods:**

- Dataset loading
- Data understanding
- Exploratory Data Analysis
- Missing value handling
- Data type conversion
- Customer ID removal
- Target encoding
- Churn distribution analysis
- Feature and target separation
- Numerical and categorical feature identification
- One-Hot Encoding
- StandardScaler
- Train-test splitting
- Pipeline-based preprocessing
- Random Forest Classification
- Classification Report
- Confusion Matrix
- ROC-AUC evaluation
- Feature importance analysis

**Business Insights:**

- Month-to-month contracts show higher churn risk.
- Customers with lower tenure are more likely to leave.
- Higher monthly charges can be associated with increased churn sensitivity.

**Business Recommendations:**

- Offer suitable incentives for long-term contracts.
- Focus retention efforts on new customers.
- Review pricing and service bundles for high-risk customers.

**Concepts Applied:** Customer Churn Prediction, Binary Classification, Feature Engineering, Business Analytics, Predictive Modeling.

## 🔄 8. End-to-End Machine Learning Workflow

The following workflow summarizes the stages involved in building a Machine Learning solution.

| Stage                       | Explanation                                       |
| --------------------------- | ------------------------------------------------- |
| Problem Statement           | Identify the real-world problem.                  |
| Objective                   | Define what the model should achieve.             |
| Data Collection             | Gather relevant data.                             |
| Data Ingestion              | Import data into the working environment.         |
| Data Understanding          | Explore structure, statistics, and distributions. |
| EDA                         | Identify patterns, relationships, and anomalies.  |
| Feature Engineering         | Create, select, and transform useful features.    |
| Input and Output Separation | Separate independent variables and target.        |
| Train-Test Split            | Divide data for training and evaluation.          |
| Data Preprocessing          | Clean, encode, and scale features.                |
| Model Building              | Select and train an appropriate algorithm.        |
| Model Evaluation            | Measure model performance.                        |
| Model Selection             | Select a suitable model based on evaluation.      |
| Model Saving                | Save the trained model.                           |
| Model Loading               | Load the saved model for predictions.             |
| Deployment                  | Make the model accessible through an application. |
| Monitoring                  | Observe model performance after deployment.       |

## 🧰 9. Common Python Libraries & Their Uses

| Library      | Purpose                                       |
| ------------ | --------------------------------------------- |
| Pandas       | Data manipulation and analysis                |
| NumPy        | Numerical computations                        |
| Matplotlib   | Data visualization                            |
| Seaborn      | Statistical visualization                     |
| Scikit-learn | Machine Learning algorithms and preprocessing |
| NLTK         | Natural Language Processing                   |
| OpenCV       | Computer Vision and image processing          |
| Joblib       | Model serialization                           |
| Gradio       | Interactive Machine Learning applications     |
| Streamlit    | Data applications and dashboards              |

## 📂 10. Repository Structure

The repository is organized into separate folders for algorithms, projects, assignments, classroom notebooks, datasets, and learning materials.

```text
Innomatics_Research_Labs_Coaching_ML_Module/
│
├── Decision Tree & Random Forest Classifier/
│   ├── Decision Tree/
│   │   ├── Decision Tree Regressor.ipynb
│   │   └── housing_price_dataset.csv
│   ├── Random Forest/
│   │   └── Random Forest Classifier.ipynb
│   └── Topic_ Decision Tree Regressor & Random Forest Classifier.docx
│
├── KNN/
│   ├── Blog/
│   ├── Docs/
│   └── Tasks/
│
├── Linear Regression/
│   ├── Linear_Regression.ipynb
│   ├── Linear Regression/
│   └── Logistic Regression/
│
├── Logistic Regression/
│   ├── Logistic_Regression.ipynb
│   ├── logistic_regression_model.pkl
│   └── standard_scaler.pkl
│
├── NLP/
│   ├── Project/
│   │   ├── BBC_News_Article_Classification.ipynb
│   │   ├── Telco_Customer_Churn_Reason_Categorizer.ipynb
│   │   ├── bbc_news_model.pkl
│   │   └── bbc_tfidf_vectorizer.pkl
│   ├── Spam_project.ipynb
│   ├── spam.csv
│   └── Project.zip
│
├── Navie Bayes/
│   └── Navie Bayes/
│       ├── Navie Bayes.ipynb
│       ├── app.py
│       ├── count_vectorizer.pkl
│       └── sentiment_model.pkl
│
├── OpenCv/
│   └── Project/
│       ├── Fresh_Rotten_Fruit_Classification_OpenCV.ipynb
│       ├── best_fruit_classifier.pkl
│       └── sample fruit images
│
├── Project/
│   ├── House_Price_Prediction.ipynb
│   ├── House Price Prediction - sir.ipynb
│   └── housing_price_dataset.csv
│
├── Tasks/
│   ├── ML BLOG/
│   ├── projects/
│   └── Machine Learning Pipeline .png
│
├── Docs/
│   ├── Blog 1 _ ML Workflow.docx
│   ├── MNIST/
│   └── learning resources
│
├── class/
│   ├── dated classroom notebooks
│   ├── Decision Tree.ipynb
│   ├── Encoding and train_test_split.ipynb
│   ├── Linear Regression 3.ipynb
│   ├── Naive Bayes Types.ipynb
│   └── SVM.ipynb
│
├── notes/
│   ├── Machine Learning day-wise notes
│   └── House Price Prediction resources
│
├── Business Problems.pdf
├── Machine Learning Framework – Fill in the Blanks.docx
├── Student_Performance.csv
├── experience_salary.csv
└── README.md
```

*Note: This is a representative structure of the repository. Some folders contain additional nested assignments, datasets, documentation, and ZIP resources.*

## 🚀 11. How to Run This Repository

### Step 1: Clone the Repository

```bash
git clone https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module.git
```

### Step 2: Navigate to the Repository

```bash
cd Innomatics_Research_Labs_Coaching_ML_Module
```

### Step 3: Create a Virtual Environment (Recommended)

```bash
python -m venv ml_env
```

Activate it on Windows:

```bash
ml_env\Scripts\activate
```

### Step 4: Install Commonly Used Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter nltk opencv-python gradio streamlit joblib
```

Individual projects may require additional dependencies.

### Step 5: Launch Jupyter Notebook

```bash
jupyter notebook
```

### Step 6: Open a Project

Navigate to the required algorithm or project folder and open the corresponding `.ipynb` notebook.

Execute the notebook cells sequentially, ensuring that the required datasets and supporting files are available in the expected locations.

## 🎓 12. Skills & Learning Outcomes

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
- Cross-Validation
- Linear and Logistic Regression
- KNN, Naive Bayes, Decision Tree, Random Forest, and SVM
- Natural Language Processing
- Text Classification and Sentiment Analysis
- Computer Vision and Image Processing
- Model Saving and Loading
- Interactive Application Development
- Machine Learning Deployment
- Git and GitHub

## 🔮 13. Future Enhancements

- Explore additional Machine Learning algorithms.
- Experiment with hyperparameter optimization.
- Improve model performance through feature selection and engineering.
- Explore advanced NLP techniques and transformer-based models.
- Implement additional Computer Vision projects.
- Build more interactive applications using Streamlit and Gradio.
- Deploy selected projects with suitable production configurations.
- Add detailed project-specific documentation and visualizations.

## 🏁 14. Conclusion

This repository represents my hands-on Machine Learning learning journey at Innomatics Research Labs.

It combines theoretical concepts, classroom exercises, algorithm-based assignments, and practical projects to demonstrate how Machine Learning techniques can solve real-world problems.

By working on regression, classification, NLP, and Computer Vision projects, I have gained practical experience in the end-to-end Machine Learning workflow, from understanding datasets to developing and evaluating predictive models.

I will continue expanding this repository as I learn and implement more Machine Learning concepts and projects.

## 👩‍💻 15. About Me

**Bhuvaneshwari Rebba**

Aspiring Data Analyst | Machine Learning | Data Science | Python | SQL | Power BI

Machine Learning trainee at Innomatics Research Labs, building practical experience through hands-on assignments, algorithm implementations, and end-to-end projects.

🔗 **GitHub Profile:** [Bhuvaneshwari244](https://github.com/Bhuvaneshwari244)

🔗 **Machine Learning Repository:** [Innomatics Research Labs – ML Module](https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module)

---

⭐ If you find this repository useful, feel free to explore and star it!

**Learn | Implement | Analyze | Build | Improve**

\#MachineLearning #Python #DataScience #ArtificialIntelligence #ScikitLearn #NLP #ComputerVision #InnomaticsResearchLabs
