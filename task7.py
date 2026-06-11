# ==========================================================
# Task 7: Principal Component Analysis (PCA)
# Platform: VS Code
# ==========================================================

# Step 1: Import Libraries

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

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

print("Dataset Loaded Successfully\n")

print(data.head())

# ----------------------------------------------------------
# Step 3: Standardize the Data
# ----------------------------------------------------------

scaler = StandardScaler()

scaled_data = scaler.fit_transform(data)

print("\nData Standardization Completed")

# ----------------------------------------------------------
# Step 4: Apply PCA
# ----------------------------------------------------------

# Reduce dimensions to 2 principal components
pca = PCA(n_components=2)

principal_components = pca.fit_transform(scaled_data)

# Create new DataFrame
pca_data = pd.DataFrame(
    data=principal_components,
    columns=['PC1', 'PC2']
)

print("\nPCA Applied Successfully")

# ----------------------------------------------------------
# Step 5: Explained Variance Ratio
# ----------------------------------------------------------

print("\nExplained Variance Ratio:\n")

print(pca.explained_variance_ratio_)

# ----------------------------------------------------------
# Step 6: Visualize PCA Result
# ----------------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    pca_data['PC1'],
    pca_data['PC2']
)

plt.title("PCA Visualization")

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.grid(True)

plt.show()

# ----------------------------------------------------------
# Step 7: Documentation
# ----------------------------------------------------------

print("\nDocumentation:")
print("This project implements Principal Component")
print("Analysis (PCA) for dimensionality reduction.")

print("\nSteps Performed:")
print("1. Loaded Iris Dataset")
print("2. Standardized the data")
print("3. Applied PCA")
print("4. Reduced dimensions to 2 components")
print("5. Calculated explained variance ratio")
print("6. Visualized principal components")

print("\nObservation:")
print("PCA successfully reduced dataset dimensions")
print("while preserving important information.")