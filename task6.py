# ==========================================================
# Task 6: Text Classification using Naive Bayes
# Platform: VS Code
# ==========================================================

# Step 1: Import Libraries

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer

from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# ----------------------------------------------------------
# Step 2: Create Sample Dataset
# ----------------------------------------------------------

# Text messages
texts = [
    "Congratulations you won a lottery",
    "Claim your free prize now",
    "Limited time offer hurry up",
    "Meeting is scheduled tomorrow",
    "Please submit the assignment",
    "Let's go for lunch today",
    "Win cash reward instantly",
    "Your account has been credited",
    "Important project discussion today",
    "Free mobile recharge available"
]

# Labels
# spam = 1
# ham = 0

labels = [1, 1, 1, 0, 0, 0, 1, 0, 0, 1]

# Create DataFrame
data = pd.DataFrame({
    'Text': texts,
    'Label': labels
})

print("Dataset Loaded Successfully\n")

print(data)

# ----------------------------------------------------------
# Step 3: Text Preprocessing
# ----------------------------------------------------------

# Convert text into numerical vectors
vectorizer = CountVectorizer(
    lowercase=True,
    stop_words='english'
)

X = vectorizer.fit_transform(data['Text'])

y = data['Label']

print("\nText Preprocessing Completed")

# ----------------------------------------------------------
# Step 4: Split Dataset
# ----------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

print("\nData Splitting Completed")

# ----------------------------------------------------------
# Step 5: Create Naive Bayes Model
# ----------------------------------------------------------

model = MultinomialNB()

print("\nNaive Bayes Model Created")

# ----------------------------------------------------------
# Step 6: Train the Model
# ----------------------------------------------------------

model.fit(X_train, y_train)

print("\nModel Training Completed")

# ----------------------------------------------------------
# Step 7: Make Predictions
# ----------------------------------------------------------

y_pred = model.predict(X_test)

print("\nPrediction Completed")

# ----------------------------------------------------------
# Step 8: Evaluate the Model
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
# Step 9: Test Custom Sentence
# ----------------------------------------------------------

test_message = ["Free lottery prize available"]

test_vector = vectorizer.transform(test_message)

prediction = model.predict(test_vector)

print("\nCustom Message Prediction:\n")

if prediction[0] == 1:
    print("Spam Message")
else:
    print("Ham Message")

# ----------------------------------------------------------
# Step 10: Documentation
# ----------------------------------------------------------

print("\nDocumentation:")
print("This project implements Text Classification")
print("using Naive Bayes Algorithm.")

print("\nSteps Performed:")
print("1. Created text dataset")
print("2. Preprocessed text data")
print("3. Split dataset into training and testing")
print("4. Created Naive Bayes model")
print("5. Trained the model")
print("6. Predicted text categories")
print("7. Evaluated model performance")

print("\nObservation:")
print("The Naive Bayes classifier successfully")
print("classified text messages as spam or ham.")