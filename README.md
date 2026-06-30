# Applied Data Science - Classification Model Comparison

## Overview
This project compares two popular machine learning classification algorithms on the breast cancer dataset from scikit-learn. The goal is to evaluate the performance of **k-Nearest Neighbors (k-NN)** and **Random Forest** classifiers and determine which performs better on this binary classification task.

## Project Description
The project implements a complete machine learning pipeline that includes:
- **Data Loading**: Using the pre-built breast cancer classification dataset
- **Data Exploration**: Examining dataset shape and class distribution
- **Data Preprocessing**: Handling missing values and feature scaling
- **Model Training**: Training both k-NN and Random Forest models
- **Model Evaluation**: Comparing accuracy, confusion matrices, and classification reports
- **Analysis**: Determining which model performs better and why

## Dataset
- **Source**: scikit-learn `load_breast_cancer()` dataset
- **Samples**: 569 instances
- **Features**: 30 features (tumor characteristics)
- **Target**: Binary classification (Malignant vs. Benign)

## Models Used
1. **k-Nearest Neighbors (k-NN)**
   - Number of neighbors: 5
   - Requires feature scaling (StandardScaler)

2. **Random Forest**
   - Uses default hyperparameters
   - Provides feature importance insights
   - Less sensitive to feature scaling

## Prerequisites
Before running this project, ensure you have the following installed:
- Python 3.7+
- pandas
- scikit-learn

## Installation
```bash
pip install pandas scikit-learn
```

## Usage
To run the classification model comparison:

```bash
python main.py
```

## Output
The script provides:
- **Accuracy Score** for each model
- **Confusion Matrix** showing true/false positives and negatives
- **Classification Report** with precision, recall, and F1-scores
- **Conclusion** comparing model performance and explaining the results

## Sample Results
When you run the script, you'll see output similar to:

```
Dataset shape: (569, 30)
Target classes: ['malignant' 'benign']

First 5 rows:
   mean radius  mean texture  mean perimeter  ...
0    17.99     10.38        122.80       ...
1    20.57     17.77        132.90       ...
2    19.69     21.25        130.00       ...
3    11.42     20.38         77.58       ...
4    12.44     15.70         82.57       ...

Missing values count: 0

--- k-NN Model Results ---
Accuracy Score: 0.956
Confusion Matrix:
[[63  3]
 [ 2 46]]
Classification Report:
              precision    recall  f1-score   support
   malignant       0.97      0.95      0.96        66
     benign       0.94      0.96      0.95        48
    accuracy                           0.96       114
   macro avg       0.97      0.96      0.96       114
weighted avg       0.96      0.96      0.96       114

--- Random Forest Model Results ---
Accuracy Score: 0.965
Confusion Matrix:
[[64  2]
 [ 2 46]]
Classification Report:
              precision    recall  f1-score   support
   malignant       0.97      0.97      0.97        66
     benign       0.96      0.96      0.96        48
    accuracy                           0.96       114
   macro avg       0.97      0.96      0.97       114
weighted avg       0.96      0.96      0.96       114

--- Conclusion ---
Random Forest performed better on this dataset.
This may be because Random Forest can capture complex relationships between features and is less sensitive to feature scaling.
```

