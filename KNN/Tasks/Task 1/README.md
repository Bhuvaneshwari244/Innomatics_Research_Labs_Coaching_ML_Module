💵 Banknote Authentication Using K-Nearest Neighbors (KNN)
<p align="center">
  <b>A Machine Learning Classification Project</b><br>
  <i>Identifying genuine and forged banknotes using numerical features and distance-based learning.</i>
</p>🎯 Problem Statement
Build a binary classification model that uses numerical measurements extracted from banknote images to predict whether a banknote is genuine or forged.
- Task: Supervised binary classification
- Algorithm: K-Nearest Neighbors (KNN)
- Target: Class (0 = Genuine, 1 = Forged)
📊 Dataset
File: data_banknote_authentication.txt
Item	Details
Records	1,372
Columns	5
Input features	4
Missing values	0
Duplicate records detected	24


Feature	Description
Variance	Variance of the wavelet-transformed image
Skewness	Skewness of the wavelet-transformed image
Curtosis	Kurtosis of the wavelet-transformed image
Entropy	Entropy of the image
Class	0 (Genuine), 1 (Forged)


Class counts observed: 762 genuine (class 0) and 610 forged (class 1).
🛠️ Technologies, Languages & Methods
- Language: Python
- Environment: Jupyter Notebook
- Libraries: Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
- EDA: shape, info(), describe(), class distribution, feature histograms, correlation heatmap
- Preprocessing: numeric conversion, missing/duplicate checks, feature-target separation, stratified train-test split, StandardScaler
- Model: KNeighborsClassifier(n_neighbors=5, metric='minkowski')
- Distance metrics compared: Minkowski, Manhattan, Hamming, Chebyshev
- Evaluation: accuracy, confusion matrix, precision, recall, F1-score, classification report
🔄 Project Workflow
1. Import required libraries.
2. Load the text dataset into a Pandas DataFrame.
3. Inspect sample records, dimensions, data types, and statistical summary.
4. Check missing values and duplicate records.
5. Explore target-class counts and visualize the class distribution.
6. Visualize feature distributions and correlations.
7. Separate independent features (X) and target (y).
8. Split the data into 80% training and 20% testing sets using random_state=42 and stratify=y.
9. Fit StandardScaler on training features and transform both training and test features.
10. Train KNN with k=5 and Minkowski distance.
11. Predict test labels and compare actual versus predicted values.
12. Compare four distance metrics.
13. Scale a new sample with the fitted scaler and predict its class.
14. Evaluate with accuracy, confusion matrix, and classification report.
🧠 Why KNN and StandardScaler?
KNN is an instance-based supervised learning algorithm. It finds the k closest training observations to a new sample and predicts the majority class among those neighbors.

KNN uses distances, so features with larger numeric ranges can dominate the calculation. StandardScaler standardizes the input features. The scaler is fitted only on the training data and then applied to the test data to avoid using test-set information during fitting.
📈 Results
Main KNN model
Evaluation item	Result
Neighbors (k)	5
Distance metric	Minkowski
Training samples	1,097
Testing samples	275
Test accuracy	100.00%


The notebook's classification report shows precision, recall, and F1-score of 1.00 for both classes on this test split.
Distance metric comparison
Distance metric	Accuracy
Minkowski	100.00%
Manhattan	100.00%
Hamming	48.36%
Chebyshev	100.00%


Hamming distance is not a natural choice for these continuous-valued measurements, which helps explain why it performed poorly in this experiment.
Evaluation caution: The notebook identifies 24 duplicate records but does not remove them before the train-test split. Identical records may therefore occur in both partitions and contribute to an overly optimistic score. The 100% accuracy is specific to this experiment and should not be presented as guaranteed real-world performance. A useful next step is to remove or group duplicates before splitting and evaluate again.

🗂️ Project Structure
Task 1/
├── KNN Task1.ipynb
├── data_banknote_authentication.txt
├── README.md
└── README_KNN_Classification.md
▶️ How to Run
1. Clone or download the repository.
2. Open the KNN/Tasks/Task 1/ directory.
3. Install dependencies:pip install pandas numpy matplotlib seaborn scikit-learn jupyter
4. Start Jupyter:jupyter notebook
5. Open KNN Task1.ipynb and run cells from top to bottom. Keep the dataset file in the same folder as the notebook.
💡 Key Learnings
- Understanding supervised learning and binary classification.
- Exploring numerical data with Pandas and visualization libraries.
- Checking missing values, duplicates, and class distribution.
- Separating features and target labels.
- Applying stratified train-test splitting and feature scaling.
- Implementing KNN with Scikit-learn.
- Comparing distance metrics and interpreting evaluation metrics.
- Understanding how duplicate records can affect model evaluation.
🚀 Possible Improvements
- Remove or group duplicate records before splitting.
- Use cross-validation for a more robust performance estimate.
- Tune the number of neighbors (k).
- Build a reproducible Scikit-learn pipeline combining scaling and KNN.
👩‍💻 Author
Bhuvaneshwari Rebba
Machine Learning project completed as part of the Innomatics Research Labs – Coaching ML Module.
🔗 Project Repository
View Task 01 – KNN Classification on GitHub
⭐ Feedback and suggestions are welcome!
