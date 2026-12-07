# Credit Card Fraud Detection

A Machine Learning project to identify fraudulent credit card transactions, built with Python, Scikit-learn and SMOTE.

## Problem
Banks process lakhs of card transactions every day, and only a tiny share are fraud. The goal is to flag those fraud transactions automatically, without blocking too many genuine customers.

## Dataset
- Credit card transactions by European cardholders, September 2013 (ULB Machine Learning Group, also on Kaggle)
- 284,807 transactions, 492 fraud (about 0.17%), so the data is highly imbalanced
- `V1`–`V28` are PCA-transformed features (for privacy), plus `Time`, `Amount` and `Class` (1 = Fraud, 0 = Normal)

## Approach
1. Exploratory Data Analysis: class imbalance and transaction amounts
2. Stratified train/test split (80/20) and scaling of `Time` and `Amount`
3. Baseline Logistic Regression to show why accuracy is misleading
4. SMOTE applied **only to the training data** to balance fraud cases
5. Random Forest classifier
6. Evaluation with Precision, Recall, F1-score, ROC-AUC and a confusion matrix
7. Feature importance

## Results
<!-- Fill these in from Section 10 of the notebook after you run it -->
| Metric | Value |
| --- | --- |
| Recall (frauds caught) | __ % |
| Precision (correct fraud alerts) | __ % |
| F1-score | __ % |
| ROC-AUC | __ |

## Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, imbalanced-learn (SMOTE)

## How to Run
1. Open `Credit_Card_Fraud_Detection.ipynb` in Google Colab or Jupyter.
2. Run all cells. The dataset downloads automatically; if not, upload `creditcard.csv` from Kaggle.
