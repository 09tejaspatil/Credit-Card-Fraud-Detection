# 💳 Credit Card Fraud Detection (End-to-End ML System)

An end-to-end Machine Learning and Data Engineering project to detect fraudulent credit card transactions from highly imbalanced financial datasets (fewer than 0.2% fraud).

---

## 🚀 Tech Stack
- **Languages & Core**: Python 3.10+, SQL (SQLite)
- **Machine Learning**: XGBoost Classifier, Scikit-learn
- **Data Balancing**: SMOTE (`imbalanced-learn`)
- **Data Preprocessing**: `RobustScaler`
- **Visualization**: Matplotlib, Seaborn, Plotly Express
- **Web Interface**: Streamlit

---

## 📁 Project Structure

```
Credit Card Fraud Detection/
├── data/
│   ├── creditcard.csv       # Kaggle dataset (284,807 transactions)
│   ├── fraud.db             # SQLite database
│   └── sample_test.csv      # Sample dataset for web UI testing (50 fraud, 450 normal)
├── models/
│   ├── xgb_model.joblib     # Trained XGBoost model
│   ├── scaler.joblib        # Fitted RobustScaler
│   └── feature_columns.joblib # Feature names
├── outputs/                 # Evaluation and EDA charts
│   ├── class_distribution.png
│   ├── amount_boxplot.png
│   ├── correlation.png
│   ├── confusion_matrix.png
│   ├── pr_curve.png
│   └── feature_importance.png
├── load_to_sql.py           # Loads raw CSV into indexed SQLite database
├── eda.py                   # SQL analysis & exploratory data visualizations
├── train.py                 # Scaling, SMOTE oversampling, XGBoost training & evaluation
├── generate_sample.py       # Helper to generate test batch CSV
├── app.py                   # Interactive Streamlit Web UI
├── requirements.txt         # Dependencies
└── README.md
```

---

## ⚙️ Workflow & Steps

### 1. Load Data into SQLite
```bash
python load_to_sql.py
```
Loads transactions into `data/fraud.db` with an index on `Class` for optimized query execution.

### 2. SQL Fraud Analysis & EDA
```bash
python eda.py
```
Executes targeted SQL queries to uncover fraud patterns:
- Class imbalance breakdown (~0.17% fraud rate)
- Transaction amount statistics (mean, max, min for fraud vs normal)
- Fraud distribution across hours of the day
- Fraud rate across transaction amount buckets (`0-10`, `10-100`, `100-500`, `500+`)
- Generates EDA plots in `outputs/`.

### 3. Model Training with SMOTE & XGBoost
```bash
python train.py
```
- Performs a **Stratified Train/Test Split** (80/20) to maintain class ratio.
- Fits `RobustScaler` **only on the training set** to handle heavy outliers in `Amount` and `Time`.
- Applies **SMOTE** exclusively on the training set (`sampling_strategy=0.5`).
- Trains an **XGBoost Classifier** (`n_estimators=300`, `max_depth=6`, `eval_metric="aucpr"`).
- Evaluates using Precision, Recall, F1-Score, ROC-AUC, PR-AUC, and Confusion Matrix.
- Saves artifacts in `models/` and evaluation charts in `outputs/`.

#### Real Experimental Evaluation Results:
| Metric | Value | Meaning in Context |
| :--- | :--- | :--- |
| **Precision** | **78.50%** (0.7850) | High trust in alerts; minimizes false fraud alerts for legitimate customers |
| **Recall** | **85.71%** (0.8571) | Catches the vast majority of real fraud occurrences (84 of 98 fraud cases in test set) |
| **F1-Score** | **81.95%** (0.8195) | Balanced harmonic mean between precision and recall |
| **ROC-AUC** | **97.81%** (0.9781) | Overall discriminative capacity across all potential thresholds |
| **PR-AUC** | **87.32%** (0.8732) | Highly informative metric for severely imbalanced test sets (0.17% fraud) |

**Confusion Matrix (Test Set: 56,962 transactions):**
- **True Negative (TN)**: 56,841 (Normal predicted Normal)
- **False Positive (FP)**: 23 (Normal incorrectly flagged as Fraud)
- **False Negative (FN)**: 14 (Fraud missed)
- **True Positive (TP)**: 84 (Fraud correctly detected)

### 4. Interactive Web Application
```bash
streamlit run app.py
```
Features:
- **Batch Prediction**: Upload a CSV of transactions, adjust the decision threshold with a slider, visualize fraud probability distributions, view flagged transactions, and download full prediction reports.
- **Single Transaction**: Interactively test single transactions by inputting Amount, Time, and PCA features (V1-V28).
- **Model Performance**: Visual dashboard displaying the Confusion Matrix, Precision-Recall Curve, and Top 15 Feature Importances.

---

## 📊 Evaluation & Interview Highlights

- **Why not Accuracy?** With a 99.83% negative class distribution, predicting "Not Fraud" for every transaction yields 99.83% accuracy while catching zero fraud. **PR-AUC, Precision, Recall, and F1-Score** are the honest metrics for extreme class imbalance.
- **Why SMOTE?** Balances decision boundaries by synthesizing minority class samples rather than duplicating them. Applied strictly after splitting to avoid data leakage.
- **Why RobustScaler?** Standard scaler is severely distorted by extreme financial transaction amounts. RobustScaler utilizes median and IQR.
- **Why XGBoost?** Superior handling of tabular data, complex non-linear feature interactions, missing values, and high resistance to overfitting with regularization.

