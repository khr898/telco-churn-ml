# Telco Customer Churn Prediction

Binary classification project predicting whether a telecom customer will churn (`Yes` / `No`) for CM2604 Machine Learning Coursework.

## What's Inside
- `telco_churn.ipynb` — Main Jupyter notebook covering data cleaning, exploratory data analysis, preprocessing pipelines, baseline vs. tuned model training, and evaluation charts.
- `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` — Telco Customer Churn dataset.
- `outputs/figures/` — Generated plots for class distribution, feature relationships, confusion matrices, and ROC curves.

## Models & Workflow
1. **Cleaning & Preprocessing:** Converted `TotalCharges` blanks (at `tenure == 0`) to `0.0`, dropped `customerID`, used a stratified 80/20 train/test split (`random_state=42`), and wrapped `StandardScaler` + `OneHotEncoder` inside a scikit-learn `Pipeline` to prevent data leakage.
2. **Experimental Settings:** Compared default library baselines against 5-fold stratified `GridSearchCV` models tuned for churn `F1` across **KNN**, **Logistic Regression**, and **Random Forest**.
3. **Summary Results (Test Set):**
   - Tuned Random Forest: `F1 = 0.621`, `Recall = 0.714`, `Precision = 0.549`, `ROC-AUC = 0.836`
   - Tuned Logistic Regression: `F1 = 0.618`, `Recall = 0.786`, `Precision = 0.509`, `ROC-AUC = 0.841`
   - Tuned KNN: `F1 = 0.587`, `Recall = 0.575`, `Precision = 0.599`, `ROC-AUC = 0.827`

Run all cells from top to bottom to reproduce the tables and figures in `outputs/figures/`.

## Dataset Source
- Kaggle Telco Customer Churn Dataset: [https://www.kaggle.com/datasets/blastchar/telco-customer-churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)