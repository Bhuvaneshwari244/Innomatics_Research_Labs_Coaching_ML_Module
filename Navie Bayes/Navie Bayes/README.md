# 🍽️ Restaurant Review Sentiment Classification using Naïve Bayes

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-blue?logo=python" />
  <img src="https://img.shields.io/badge/Machine%20Learning-Naive%20Bayes-orange" />
  <img src="https://img.shields.io/badge/NLP-Sentiment%20Analysis-purple" />
  <img src="https://img.shields.io/badge/Scikit--Learn-ML-yellow?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Accuracy-81%25-success" />
</p>

## 📌 Project Overview

This project implements a **Restaurant Review Sentiment Classification System** using Natural Language Processing (NLP) and Machine Learning.

The primary objective is to automatically classify customer restaurant reviews into two sentiment categories:

- **Positive (1):** Customers express satisfaction with restaurant food, service, atmosphere, or overall experience.
- **Negative (0):** Customers express dissatisfaction with restaurant food, service, atmosphere, or overall experience.

Three Naïve Bayes model configurations are implemented and compared to identify the best-performing model.

The project demonstrates an end-to-end Machine Learning workflow, starting from data loading and exploratory data analysis to text preprocessing, feature extraction, model training, evaluation, prediction, model saving, and application preparation.

## 🎯 Problem Statement

Manually analyzing thousands of customer reviews is time-consuming.

The objective is to develop a Machine Learning model that understands customer opinions from textual restaurant reviews and automatically predicts whether a review expresses positive or negative sentiment.

## 🛠️ Technologies, Techniques & Methods Used

| Category | Technologies / Methods |
|---|---|
| Programming Language | Python |
| Development Environment | Jupyter Notebook |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Text Processing | NLTK, Regular Expressions |
| Text Cleaning | Lowercasing, Punctuation Removal, Stopword Removal |
| Text Normalization | Porter Stemming |
| Feature Extraction | CountVectorizer, TF-IDF Vectorizer |
| Machine Learning | Multinomial Naïve Bayes, Bernoulli Naïve Bayes |
| Dataset Splitting | Train-Test Split |
| Evaluation | Accuracy, Precision, Recall, F1-Score |
| Model Persistence | Joblib |
| Application Framework | Streamlit |

## 📂 Project Structure

```text
Innomatics_Research_Labs_Coaching_ML_Module/
│
└── Navie Bayes/
    │
    └── Navie Bayes/
        │
        ├── Navie Bayes.ipynb
        ├── output.csv
        ├── sentiment_model.pkl
        ├── count_vectorizer.pkl
        └── app.py
```

*Note: The model files and Streamlit application are generated or used as part of the workflow. Their presence in the repository depends on whether they have been committed to GitHub.*

## 📊 Dataset Description

The project uses a restaurant review dataset containing customer feedback and corresponding sentiment labels.

**Original Dataset Shape:** 1000 rows × 2 columns.

| Column | Description |
|---|---|
| Review | Customer-written restaurant review |
| Liked | Sentiment classification label |

**Target Variable:**

- `1` – Positive Review
- `0` – Negative Review

### Dataset Characteristics

- Total records: 1000
- Total columns: 2
- Positive reviews: 500
- Negative reviews: 500
- Missing values: 0
- Duplicate records: 4

After removing duplicate records, the dataset contains **996 unique records**.

## 🔍 Exploratory Data Analysis (EDA)

EDA was performed to understand the dataset before building the Machine Learning models.

The following activities were performed:

1. Displayed the first 10 and last 5 records.
2. Checked dataset dimensions using `shape`.
3. Examined column names and corrected unnecessary spaces.
4. Checked data types and non-null values using `info()`.
5. Generated statistical summaries using `describe()`.
6. Analyzed positive and negative sentiment distribution.
7. Checked missing values.
8. Identified duplicate records.
9. Analyzed restaurant review lengths.
10. Visualized sentiment distribution and review length distribution.

### Visualizations

- Positive vs Negative Review Distribution.
- Restaurant Review Length Histogram.
- Confusion Matrix Heatmaps.
- Model Performance Comparison.

## 🧹 Data Cleaning and Text Preprocessing

Text preprocessing is an important step because Machine Learning algorithms cannot directly understand raw textual reviews.

The following preprocessing operations were performed:

1. **Lowercasing:** Converts all text into lowercase to maintain consistency.
2. **Contraction Expansion:** Converts negative contractions such as `didn't` into `did not`.
3. **Number Removal:** Removes unnecessary numerical characters.
4. **Punctuation Removal:** Removes punctuation marks.
5. **Special Character Removal:** Removes unwanted symbols.
6. **Extra Space Removal:** Removes unnecessary spaces.
7. **Stopword Removal:** Removes commonly occurring words that provide limited useful information.
8. **Stemming:** Uses PorterStemmer to reduce words to their root-like forms.

### Important Preprocessing Decision

Negative words such as `not`, `no`, and `nor` are preserved during stopword removal.

For example:

Original Review:
```text
Crust is not good.
```

Cleaned Review:
```text
crust not good
```

Preserving negative words is important because removing them can change the sentiment of a sentence.

## ⚙️ Feature Extraction

Machine Learning algorithms require numerical input. Therefore, textual reviews are converted into numerical feature representations.

Two feature extraction techniques were compared.

### 1. CountVectorizer

CountVectorizer converts text into numerical features based on the frequency of words in each review.

Example:

```text
Review: food good food
```

Numerical representation:

```text
food = 2
good = 1
```

### 2. TF-IDF Vectorizer

TF-IDF stands for Term Frequency–Inverse Document Frequency.

It assigns importance to words based on their frequency in a review and how common they are across the entire collection of reviews.

Common words generally receive lower importance, while more distinctive words can receive higher importance.

## 🤖 Machine Learning Models Implemented

Three model configurations were developed and evaluated.

### Model 1: Multinomial Naïve Bayes + CountVectorizer

- Converts reviews into word-frequency features.
- Uses Multinomial Naïve Bayes for classification.
- Learns patterns from word frequencies to predict sentiment.

### Model 2: Multinomial Naïve Bayes + TF-IDF

- Converts reviews into TF-IDF numerical features.
- Uses Multinomial Naïve Bayes.
- Evaluates whether word importance weighting improves classification performance.

### Model 3: Bernoulli Naïve Bayes + Binary Features

- Uses binary word-presence features.
- Represents each word as present (1) or absent (0).
- Uses Bernoulli Naïve Bayes for classification.

## 📈 Model Evaluation and Performance Comparison

The dataset was divided into training and testing sets.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 796 | 80% |
| Testing | 200 | 20% |
| Total | 996 | 100% |

`random_state=42` was used for reproducibility, and `stratify=y` was applied to maintain the sentiment distribution across training and testing sets.

### Performance Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Multinomial NB + CountVectorizer | **81%** | **79.81%** | 83% | **81.37%** |
| Multinomial NB + TF-IDF | 79% | 76.36% | **84%** | 80% |
| Bernoulli NB + Binary Features | 79.5% | 77.57% | 83% | 80.19% |

### Best Model

**Multinomial Naïve Bayes + CountVectorizer**

- Accuracy: 81%
- Precision: 79.81%
- Recall: 83%
- F1-Score: 81.37%

Based on the evaluation results, Multinomial Naïve Bayes with CountVectorizer achieved the highest accuracy and F1-score among the three tested configurations.

### Evaluation Metrics

- **Accuracy:** Measures the percentage of correctly classified reviews.
- **Precision:** Measures how many reviews predicted as positive were actually positive.
- **Recall:** Measures how many actual positive reviews were correctly identified.
- **F1-Score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Displays correct and incorrect predictions for each class.

### Confusion Matrix – Best Model

```text
                 Predicted
                 Negative  Positive

Actual Negative      79       21
Actual Positive      17       83
```

The model correctly classified 162 out of 200 test reviews.

## 🔮 Prediction on New Reviews

The selected model was tested using new restaurant reviews that were not part of the original dataset.

Example reviews:

```python
new_reviews = [
    "The food was absolutely delicious and the service was excellent.",
    "The food was terrible and the staff was very rude.",
    "I loved the atmosphere and the food was amazing.",
    "The restaurant was dirty and the food was not tasty.",
    "Great experience, friendly staff and wonderful food."
]
```

The model successfully predicted positive and negative sentiments for these example reviews.

The same preprocessing function and fitted CountVectorizer were reused for new inputs to maintain consistency.

## 💾 Model Saving and Loading

The selected model and fitted vectorizer were saved using Joblib.

**Saved Files:**

| File | Purpose |
|---|---|
| `sentiment_model.pkl` | Stores the trained Multinomial Naïve Bayes model |
| `count_vectorizer.pkl` | Stores the fitted CountVectorizer |

### Save Model

```python
import joblib

joblib.dump(mnb_cv, 'sentiment_model.pkl')
joblib.dump(cv, 'count_vectorizer.pkl')
```

### Load Model

```python
loaded_model = joblib.load('sentiment_model.pkl')
loaded_vectorizer = joblib.load('count_vectorizer.pkl')
```

Saving the model allows predictions on new reviews without training the model again.

## 🌐 Streamlit Application Preparation

Streamlit was installed and imported as part of the notebook workflow.

It can be used to build an interactive web application where users enter restaurant reviews and receive predicted sentiment.

The saved model and vectorizer can be integrated into the application.

*Note: Streamlit installation and the command to run `app.py` are present in the notebook. A completed, deployed application is not claimed here.*

## 📌 Key Learnings

Through this project, I gained practical experience in:

- Understanding supervised Machine Learning classification.
- Working with real-world textual datasets.
- Performing Exploratory Data Analysis.
- Cleaning and preprocessing natural language text.
- Handling stopwords while preserving negative expressions.
- Applying stemming using NLTK.
- Converting text into numerical features.
- Understanding CountVectorizer and TF-IDF.
- Implementing Multinomial and Bernoulli Naïve Bayes.
- Comparing multiple Machine Learning models.
- Evaluating classification performance.
- Predicting sentiment for new customer reviews.
- Saving and loading trained Machine Learning models using Joblib.
- Preparing a model for Streamlit application integration.

## 🚀 Future Improvements

- Experiment with additional text preprocessing techniques.
- Apply n-grams to capture word combinations.
- Perform hyperparameter optimization.
- Evaluate additional classification algorithms such as Logistic Regression and Support Vector Machines.
- Improve model performance using larger datasets.
- Develop and deploy a complete Streamlit web application.

## 👩‍💻 Author

**Bhuvaneshwari Rebba**

Machine Learning | Data Analytics | Python | NLP

**GitHub:** [Bhuvaneshwari244](https://github.com/Bhuvaneshwari244)

**Organization:** Innomatics Research Labs

**Repository:** [Innomatics Research Labs – Coaching ML Module](https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ML_Module)

---

⭐ If you find this project useful, consider giving the repository a star!
