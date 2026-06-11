# ==========================================================
# Task 10: Binary Classification using SVM
# Platform: VS Code
# ==========================================================

# Step 1: Import Libraries

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ----------------------------------------------------------
# Step 2: Load Dataset
# ----------------------------------------------------------

# Load Iris Dataset
iris = load_iris()

# Create DataFrame
data = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

# Add target column
data['target'] = iris.target

print("Dataset Loaded Successfully\n")

print(data.head())

# ----------------------------------------------------------
# Step 3: Convert to Binary Classification
# ----------------------------------------------------------

# Keep only two classes
data = data[data['target'] != 2]

# Features
X = data.iloc[:, :-1]

# Target
y = data['target']

print("\nBinary Classification Dataset Created")

# ----------------------------------------------------------
# Step 4: Split Dataset
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nData Splitting Completed")

# ----------------------------------------------------------
# Step 5: Create SVM Model
# ----------------------------------------------------------

model = SVC(
    kernel='linear'
)

print("\nSVM Model Created")

# ----------------------------------------------------------
# Step 6: Train Model
# ----------------------------------------------------------

model.fit(X_train, y_train)

print("\nModel Training Completed")

# ----------------------------------------------------------
# Step 7: Make Predictions
# ----------------------------------------------------------

y_pred = model.predict(X_test)

print("\nPrediction Completed")

# ----------------------------------------------------------
# Step 8: Evaluate Model
# ----------------------------------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nModel Evaluation:\n")

print(f"Accuracy : {accuracy:.2f}")

print("\nConfusion Matrix:\n")

print(cm)

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))

# ----------------------------------------------------------
# Step 9: Visualization
# ----------------------------------------------------------

plt.figure(figsize=(8, 5))

plt.scatter(
    X.iloc[:, 0],
    X.iloc[:, 1],
    c=y
)

plt.title("SVM Binary Classification")

plt.xlabel(iris.feature_names[0])

plt.ylabel(iris.feature_names[1])

plt.grid(True)

plt.show()

# ----------------------------------------------------------
# Step 10: Documentation
# ----------------------------------------------------------

print("\nDocumentation:")
print("This project implements Binary Classification")
print("using Support Vector Machine (SVM).")

print("\nSteps Performed:")
print("1. Loaded Iris Dataset")
print("2. Converted dataset to binary classes")
print("3. Split dataset into training and testing")
print("4. Created SVM classifier")
print("5. Trained the model")
print("6. Predicted class labels")
print("7. Evaluated model performance")
print("8. Visualized classification data")

print("\nObservation:")
print("The SVM classifier successfully")
print("performed binary classification.")