# ==========================================================
# Task 8: Simple Neural Network using TensorFlow
# Platform: VS Code
# ==========================================================

# Step 1: Import Libraries

import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential

from tensorflow.keras.layers import (
    Dense,
    Flatten
)

# ----------------------------------------------------------
# Step 2: Load Dataset
# ----------------------------------------------------------

# Load MNIST Dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

print("Dataset Loaded Successfully")

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape :", X_test.shape)

# ----------------------------------------------------------
# Step 3: Normalize Data
# ----------------------------------------------------------

X_train = X_train / 255.0
X_test = X_test / 255.0

print("\nData Normalization Completed")

# ----------------------------------------------------------
# Step 4: Display Sample Image
# ----------------------------------------------------------

plt.imshow(X_train[0], cmap='gray')

plt.title(f"Label: {y_train[0]}")

plt.axis('off')

plt.show()

# ----------------------------------------------------------
# Step 5: Create Neural Network Model
# ----------------------------------------------------------

model = Sequential()

# Input Layer + Flatten
model.add(Flatten(input_shape=(28, 28)))

# Hidden Layer
model.add(Dense(128, activation='relu'))

# Output Layer
model.add(Dense(10, activation='softmax'))

print("\nNeural Network Model Created")

# ----------------------------------------------------------
# Step 6: Compile Model
# ----------------------------------------------------------

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nModel Compilation Completed")

# ----------------------------------------------------------
# Step 7: Train Model
# ----------------------------------------------------------

print("\nTraining Model...\n")

history = model.fit(
    X_train,
    y_train,
    epochs=5,
    validation_data=(X_test, y_test)
)

# ----------------------------------------------------------
# Step 8: Evaluate Model
# ----------------------------------------------------------

loss, accuracy = model.evaluate(X_test, y_test)

print("\nModel Evaluation:\n")

print(f"Loss     : {loss:.4f}")
print(f"Accuracy : {accuracy:.4f}")

# ----------------------------------------------------------
# Step 9: Predict Sample Image
# ----------------------------------------------------------

prediction = model.predict(
    np.expand_dims(X_test[0], axis=0)
)

predicted_label = np.argmax(prediction)

print("\nPredicted Label:", predicted_label)

# Display Predicted Image
plt.imshow(X_test[0], cmap='gray')

plt.title(f"Predicted Label: {predicted_label}")

plt.axis('off')

plt.show()

# ----------------------------------------------------------
# Step 10: Plot Accuracy Graph
# ----------------------------------------------------------

plt.plot(history.history['accuracy'])

plt.plot(history.history['val_accuracy'])

plt.title("Model Accuracy")

plt.xlabel("Epoch")

plt.ylabel("Accuracy")

plt.legend(['Training Accuracy', 'Validation Accuracy'])

plt.grid(True)

plt.show()

# ----------------------------------------------------------
# Step 11: Documentation
# ----------------------------------------------------------

print("\nDocumentation:")
print("This project implements a Simple Neural Network")
print("using TensorFlow and Keras.")

print("\nSteps Performed:")
print("1. Loaded MNIST dataset")
print("2. Normalized the data")
print("3. Built neural network architecture")
print("4. Used ReLU and Softmax activation functions")
print("5. Compiled the model using Adam optimizer")
print("6. Trained the neural network")
print("7. Evaluated model accuracy")

print("\nObservation:")
print("The neural network successfully classified")
print("handwritten digit images.")