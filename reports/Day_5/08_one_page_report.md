# Customer Churn Prediction – Week 2 Day 5

## Problem

Identify customers with high predicted churn risk to prioritize retention review.

## Data

Public IBM Telco sample customer dataset. Train: 4507, validation: 1127, final test: 1409.

## Method

Created four row-wise features, used a ColumnTransformer for numeric/categorical data, and compared Logistic Regression, Random Forest and XGBoost with 5-fold CV. Tuned the strongest two on training data. Selected model and threshold using validation data only.

## Results

Chosen model: XGBoost. Validation AUC: 0.8494. Threshold: 0.5703 (validation recall 0.7525).

Final test ROC-AUC: 0.8432; F1: 0.6344; precision: 0.5476; recall: 0.7540.

Confusion matrix: TN=802, FP=233, FN=92, TP=282.

## Limitations

This is a public historical sample and uses a random split, not a future-month forecast. Feature importance shows association, not causation. The validation recall target may not transfer exactly to the test set. Business costs, calibration, fairness and drift need further evaluation.

## Recommendations

Review high-risk customers for appropriate retention support, test retention interventions before rollout, and monitor precision, recall, calibration and drift on newer representative data.