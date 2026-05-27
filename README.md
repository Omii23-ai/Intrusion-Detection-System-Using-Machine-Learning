Intrusion Detection System Using Machine Learning

A machine learning-based Intrusion Detection System (IDS) developed using the NSL-KDD dataset to classify network traffic as either normal or malicious. This project implements a complete end-to-end machine learning pipeline including preprocessing, feature engineering, feature selection, class balancing, model training, hyperparameter tuning, and performance evaluation.

📌 Project Overview

Modern networks face increasing cybersecurity threats such as:

Denial-of-Service (DoS) attacks
Unauthorized access
Network probing
Malicious traffic behavior

Traditional rule-based intrusion detection systems struggle to identify new and evolving threats. This project explores how machine learning models can be used to automatically detect malicious network activity.

The project uses the NSL-KDD dataset, a benchmark dataset commonly used for intrusion detection research.

🎯 Project Goals
Build a machine learning-based intrusion detection system
Detect malicious network traffic automatically
Compare multiple machine learning models
Analyze precision, recall, F1-score, and false positives
Understand the trade-offs between attack detection and false alarms
📊 Dataset Information

Dataset Used:

NSL-KDD Dataset

Dataset Characteristics:

Dataset	Samples	Features
Training Set	125,973	43
Testing Set	22,544	43

The dataset contains:

network connection statistics
protocol information
service information
traffic behavior patterns
error rates

The original dataset contains multiple attack categories, which were converted into a binary classification problem:

0 → Normal Traffic
1 → Attack Traffic
⚙️ Technologies Used
Python
Pandas
NumPy
Scikit-learn
Matplotlib
Imbalanced-learn (SMOTE)
Jupyter Notebook
🧠 Machine Learning Models Used

The following supervised learning models were implemented and evaluated:

Logistic Regression
Decision Tree
Random Forest
🔄 Machine Learning Pipeline

The project follows a complete machine learning workflow:

Load dataset
Clean and preprocess data
Encode categorical features
Scale numerical features
Perform feature selection
Balance training data using SMOTE
Train machine learning models
Perform hyperparameter tuning using GridSearchCV
Evaluate model performance
Compare models and analyze results
🧹 Data Preprocessing

Preprocessing steps included:

Duplicate removal
Binary label conversion
One-hot encoding
Feature scaling using StandardScaler
Feature selection using Random Forest importance
Class balancing using SMOTE
📈 Model Evaluation Metrics

Models were evaluated using:

Accuracy
Precision
Recall
F1-score
Confusion Matrix
ROC Curve
Precision–Recall Curve
📊 Results Summary
Model	Accuracy	Precision	Recall	F1-score
Logistic Regression	~78%	High	Moderate	Moderate
Decision Tree	~78%	0.97	0.63	0.77
Random Forest	~77%	0.97	0.62	0.76
Key Findings
All models achieved reasonable intrusion detection performance
Precision for attack detection was very high (~0.97)
Recall remained moderate (~0.62–0.63)
Random Forest showed better stability across thresholds
Low recall indicates some attacks were missed
🔐 Cybersecurity Insights

This project demonstrates important cybersecurity concepts including:

Intrusion detection systems (IDS)
Network traffic classification
False positives vs false negatives
Attack detection trade-offs
Threshold optimization
Model overfitting and generalization
📂 Project Structure
intrusion-detection-project/
│
├── data/
│   ├── KDDTrain+.txt
│   └── KDDTest+.txt
│
├── notebooks/
│   └── intrusion_detection_nsl_kdd_final.ipynb
│
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── feature_selection.py
│   ├── tune_models.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── utils.py
│   └── main.py
│
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── selected_features.pkl
│   └── results.csv
│
├── requirements.txt
└── README.md
🚀 Installation

Clone the repository:

git clone https://github.com/yourusername/intrusion-detection-project.git
cd intrusion-detection-project

Install dependencies:

pip install -r requirements.txt
▶️ Running the Project

Run the full pipeline:

python src/main.py

Or open the notebook:

jupyter notebook

Then open:

notebooks/intrusion_detection_nsl_kdd_final.ipynb
📌 Future Improvements

Potential future enhancements include:

Threshold optimization
XGBoost implementation
Deep learning models (LSTM/CNN)
Real-time intrusion detection
Use of modern datasets (CICIDS2017, UNSW-NB15)
Web-based deployment
🧠 Key Takeaway

In intrusion detection systems, minimizing missed attacks (false negatives) is often more important than minimizing false alarms. This project demonstrates the importance of balancing precision and recall when designing cybersecurity machine learning systems.

👨‍💻 Author

Ankiambom Feka

Master’s in Cybersecurity
Machine Learning & Intrusion Detection Project
