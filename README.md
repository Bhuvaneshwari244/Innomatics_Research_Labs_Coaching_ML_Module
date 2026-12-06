# Machine Learning Portfolio | Innomatics Research Labs

**A collection of Machine Learning projects, practical assignments, and hands-on implementations developed during my Machine Learning training at Innomatics Research Labs.**

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/)

---

## Overview 

This repository showcases my practical learning and implementation of Machine Learning concepts through assignments, exercises, and end-to-end projects.

It covers the complete machine learning development process, from data exploration and preprocessing to model development, evaluation, and deployment.

The primary objective is to strengthen my understanding of machine learning algorithms and develop practical problem-solving skills using real-world datasets.

## Project Portfolio

### 01. Banknote Authentication – Classification

**Algorithm:** K-Nearest Neighbors (KNN)

Developed a classification model to identify authentic and counterfeit banknotes using numerical features.

**Concepts Covered**
- Exploratory Data Analysis
- Data preprocessing
- Feature scaling
- KNN classification
- Model evaluation

### 02. Concrete Compressive Strength – Regression

**Algorithm:** K-Nearest Neighbors Regression

Built a regression model to estimate concrete compressive strength based on its composition and age-related features.

**Concepts Covered**
- Data cleaning and exploration
- Feature selection
- StandardScaler
- KNN Regression
- Regression evaluation metrics

**Model Performance**

| Evaluation Metric | Result |
|---|---:|
| MAE | 7.1005 |
| RMSE | 9.1608 |
| R² Score | 0.7187 |

### 03. Restaurant Review Sentiment Analysis – NLP

**Algorithm:** Multinomial Naive Bayes

Developed a text classification application to identify restaurant reviews as positive or negative.

**Concepts Covered**
- Text preprocessing
- Tokenization
- Stopword removal
- CountVectorizer
- TF-IDF
- Naive Bayes classification
- Model serialization
- Streamlit deployment

**Model Comparison**

| Model | Accuracy |
|---|---:|
| Multinomial NB + CountVectorizer | 81% |
| Multinomial NB + TF-IDF | 79% |
| Bernoulli NB | 79.5% |

### 04. Fresh vs Rotten Fruit Classification – Computer Vision

**Algorithms:** KNN and Decision Tree

Implemented an image classification project to distinguish fresh and rotten fruits using computer vision techniques.

**Concepts Covered**
- Image processing with OpenCV
- Image preprocessing
- Feature extraction
- KNN classification
- Decision Tree classification
- Model comparison

### 05. Loan Approval Prediction – Classification

Developed a machine learning classification project to predict loan approval outcomes based on applicant information.

**Concepts Covered**
- Data analysis
- Missing value treatment
- Categorical encoding
- Feature engineering
- Classification algorithms
- Model evaluation

---


### 06. California Housing Price Prediction – Linear Regression

**Algorithm:** Linear Regression

**Objective:** Develop a regression model to predict median house values in California based on housing and demographic features.

**Project Description:**

Implemented a Linear Regression model using the California Housing dataset to understand the relationship between housing features and median property values.

**Key Concepts Covered**
- Dataset loading and exploration
- Exploratory Data Analysis (EDA)
- Feature and target separation
- Train-test splitting
- Feature scaling
- Linear Regression model development
- Model coefficients and interpretation
- Actual vs predicted value comparison
- Model prediction on new data

**Technologies Used:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook.

**Sample Prediction:** Predicted Median House Value: 2.4011 (in units of $100,000).

---

### 07. Breast Cancer Classification – Logistic Regression

**Algorithm:** Logistic Regression

**Objective:** Develop a binary classification model to classify breast tumors as Malignant or Benign using diagnostic features.

**Project Description:**

Built a Logistic Regression classification model using the Breast Cancer Wisconsin dataset. The model uses 30 numerical features to predict the classification outcome.

**Key Concepts Covered**
- Dataset loading and exploration
- Exploratory Data Analysis
- Feature and target separation
- Train-test splitting
- Feature scaling using StandardScaler
- Logistic Regression model training
- Binary classification
- Prediction using `predict()`
- Probability estimation using `predict_proba()`
- Model evaluation
- Interactive prediction interface using Gradio

**Dataset Details**

| Description | Value |
|---|---:|
| Total Features | 30 |
| Training Samples | 455 |
| Testing Samples | 114 |
| Total Samples | 569 |

**Technologies Used:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, StandardScaler, Gradio.

**Deployment:** Gradio-based interactive interface for entering diagnostic features and generating predictions.


## Technical Skills

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Algorithms | KNN, Naive Bayes, Decision Tree |
| NLP | NLTK, CountVectorizer, TF-IDF |
| Computer Vision | OpenCV |
| Development | Jupyter Notebook, VS Code |
| Deployment | Streamlit |
| Version Control | Git, GitHub |

## Machine Learning Workflow

The projects follow a structured machine learning workflow:

```text
Problem Definition
       |
Data Collection
       |
Data Understanding & EDA
       |
Data Cleaning & Preprocessing
       |
Feature Engineering
       |
Train-Test Split
       |
Model Development
       |
Model Evaluation
       |
Model Selection
       |
Model Saving
       |
Deployment
```

## Repository Structure

```text
Innomatics_Research_Labs_Coaching_ML_Module/
│
├── Docs/
├── KNN/
├── NLP/
├── Navie Bayes/
├── OpenCv/
├── Project/
├── Tasks/
├── class/
├── notes/
│
├── Business Problems.pdf
└── README.md
```

## Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module.git
```

**2. Navigate to the repository**

```bash
cd Innomatics_Research_Labs_Coaching_ML_Module
```

**3. Install the required libraries**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter nltk opencv-python streamlit joblib
```

**4. Launch Jupyter Notebook**

```bash
jupyter notebook
```

Open the required notebook to explore and execute the implementations.

## Learning Outcomes

- Understanding fundamental Machine Learning concepts.
- Applying classification and regression algorithms.
- Performing data cleaning and exploratory analysis.
- Developing NLP-based text classification applications.
- Exploring image processing and computer vision.
- Evaluating machine learning model performance.
- Saving, loading, and deploying trained models.
- Maintaining projects using Git and GitHub.

## About

**Bhuvaneshwari Rebba**

Machine Learning | Data Science | Data Analytics

Machine Learning trainee at **Innomatics Research Labs**, building practical experience through hands-on assignments, algorithm implementations, and end-to-end projects.

**GitHub:** [@Bhuvaneshwari244](https://github.com/Bhuvaneshwari244)

**Repository:** [Innomatics Research Labs – Machine Learning Module](https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module)

---

*Continuous Learning | Practical Implementation | Building Real-World Solutions*
