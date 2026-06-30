# Applied Data Science Homework
# Classification Model Comparison

import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# 1. Load classification dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Dataset shape:", X.shape)
print("Target classes:", data.target_names)
print("\nFirst 5 rows:")
print(X.head())


# 2. Check missing values
print("\nMissing values count:")
print(X.isnull().sum().sum())


# 3. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 4. Feature Scaling for k-NN
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 5. Create classification models
knn_model = KNeighborsClassifier(n_neighbors=5)
rf_model = RandomForestClassifier(random_state=42)


# 6. Train models
knn_model.fit(X_train_scaled, y_train)
rf_model.fit(X_train, y_train)


# 7. Make predictions
knn_predictions = knn_model.predict(X_test_scaled)
rf_predictions = rf_model.predict(X_test)


# 8. Evaluate k-NN model
print("\n--- k-NN Model Results ---")
print("Accuracy Score:", accuracy_score(y_test, knn_predictions))
print("Confusion Matrix:")
print(confusion_matrix(y_test, knn_predictions))
print("Classification Report:")
print(classification_report(y_test, knn_predictions, target_names=data.target_names))


# 9. Evaluate Random Forest model
print("\n--- Random Forest Model Results ---")
print("Accuracy Score:", accuracy_score(y_test, rf_predictions))
print("Confusion Matrix:")
print(confusion_matrix(y_test, rf_predictions))
print("Classification Report:")
print(classification_report(y_test, rf_predictions, target_names=data.target_names))


# 10. Short conclusion
knn_accuracy = accuracy_score(y_test, knn_predictions)
rf_accuracy = accuracy_score(y_test, rf_predictions)

print("\n--- Conclusion ---")

if rf_accuracy > knn_accuracy:
    print("Random Forest performed better on this dataset.")
    print("This may be because Random Forest can capture complex relationships between features and is less sensitive to feature scaling.")
elif knn_accuracy > rf_accuracy:
    print("k-NN performed better on this dataset.")
    print("This may be because similar samples in this dataset are close to each other after feature scaling.")
else:
    print("Both models achieved the same accuracy on this dataset.")
    print("This means both algorithms were able to classify the test data with similar performance.")

