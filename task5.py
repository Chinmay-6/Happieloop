# ==========================================================
# Task 5: Decision Tree Classifier
# Platform: VS Code
# ==========================================================

# Step 1: Import Libraries

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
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

# Add Target Column
data['target'] = iris.target

print("Dataset Loaded Successfully\n")

print(data.head())

# ----------------------------------------------------------
# Step 3: Split Dataset
# ----------------------------------------------------------

X = data.iloc[:, :-1]

y = data['target']

# Split into Training and Testing Data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nData Split Completed")

# ----------------------------------------------------------
# Step 4: Create Decision Tree Model
# ----------------------------------------------------------

model = DecisionTreeClassifier(
    criterion='gini',
    random_state=42
)

print("\nDecision Tree Model Created")

# ----------------------------------------------------------
# Step 5: Train the Model
# ----------------------------------------------------------

model.fit(X_train, y_train)

print("\nModel Trained Successfully")

# ----------------------------------------------------------
# Step 6: Make Predictions
# ----------------------------------------------------------

y_pred = model.predict(X_test)

print("\nPredictions Completed")

# ----------------------------------------------------------
# Step 7: Evaluate the Model
# ----------------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average='weighted'
)

recall = recall_score(
    y_test,
    y_pred,
    average='weighted'
)

f1 = f1_score(
    y_test,
    y_pred,
    average='weighted'
)

print("\nModel Evaluation:\n")

print(f"Accuracy  : {accuracy:.2f}")
print(f"Precision : {precision:.2f}")
print(f"Recall    : {recall:.2f}")
print(f"F1 Score  : {f1:.2f}")

print("\nClassification Report:\n")

print(classification_report(y_test, y_pred))

# ----------------------------------------------------------
# Step 8: Visualize Decision Tree
# ----------------------------------------------------------

plt.figure(figsize=(14, 8))

plot_tree(
    model,
    feature_names=iris.feature_names,
    class_names=iris.target_names,
    filled=True
)

plt.title("Decision Tree Classifier")

plt.show()

# ----------------------------------------------------------
# Step 9: Documentation
# ----------------------------------------------------------

print("\nDocumentation:")
print("This project implements a Decision Tree Classifier")

print("\nSteps Performed:")
print("1. Loaded Iris Dataset")
print("2. Split dataset into training and testing data")
print("3. Created Decision Tree model")
print("4. Trained the model")
print("5. Predicted target values")
print("6. Evaluated model performance")
print("7. Visualized Decision Tree")

print("\nObservation:")
print("The Decision Tree Classifier successfully")
print("predicted categorical outcomes.")