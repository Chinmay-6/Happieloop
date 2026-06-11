# ==========================================================
# Image Classification using MobileNetV2
# Platform: VS Code
# ==========================================================

# Step 1: Import Libraries

import numpy as np
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import filedialog

from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
    decode_predictions
)

from tensorflow.keras.preprocessing import image

# ----------------------------------------------------------
# Step 2: Load Pre-trained Model
# ----------------------------------------------------------

print("Loading MobileNetV2 Model...")

model = MobileNetV2(weights='imagenet')

print("Model Loaded Successfully")

# ----------------------------------------------------------
# Step 3: Open File Dialog to Select Image
# ----------------------------------------------------------

# Create hidden Tkinter window
root = tk.Tk()
root.withdraw()

# Open image selection dialog
img_path = filedialog.askopenfilename(
    title="Select an Image",
    filetypes=[
        ("Image Files", "*.jpg *.jpeg *.png")
    ]
)

# Check if image selected
if img_path == "":
    print("No image selected.")
    exit()

print(f"\nSelected Image: {img_path}")

# ----------------------------------------------------------
# Step 4: Load and Display Image
# ----------------------------------------------------------

img = image.load_img(img_path, target_size=(224, 224))

# Display image
plt.imshow(img)
plt.title("Selected Image")
plt.axis("off")
plt.show()

# ----------------------------------------------------------
# Step 5: Convert Image to Array
# ----------------------------------------------------------

img_array = image.img_to_array(img)

# Add extra dimension
img_array = np.expand_dims(img_array, axis=0)

# Preprocess image
img_array = preprocess_input(img_array)

# ----------------------------------------------------------
# Step 6: Predict Image Class
# ----------------------------------------------------------

print("\nPredicting...")

predictions = model.predict(img_array)

# Decode predictions
results = decode_predictions(predictions, top=3)[0]

# ----------------------------------------------------------
# Step 7: Show Prediction Results
# ----------------------------------------------------------

print("\nTop Predictions:\n")

for i, result in enumerate(results):
    print(f"{i+1}. {result[1]} --> {result[2]*100:.2f}%")

# ----------------------------------------------------------
# Step 8: Project Documentation
# ----------------------------------------------------------

print("\nDocumentation:")
print("This project uses MobileNetV2 pre-trained model")
print("for image classification.")

print("\nSteps Performed:")
print("1. Loaded pre-trained MobileNetV2 model")
print("2. Selected image from system")
print("3. Preprocessed image")
print("4. Predicted image class")
print("5. Displayed prediction results")

print("\nObservation:")
print("The model identifies objects present in images")
print("with high accuracy.")