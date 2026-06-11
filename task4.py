# ==========================================================
# Task 4: K-Means Clustering Algorithm
# Platform: VS Code
# ==========================================================

# Step 1: Import Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------
# Step 2: Load Dataset
# ----------------------------------------------------------

# Load Iris dataset
iris = load_iris()

# Create DataFrame
data = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

print("Dataset Loaded Successfully\n")

print(data.head())

# ----------------------------------------------------------
# Step 3: Data Scaling
# ----------------------------------------------------------

scaler = StandardScaler()

scaled_data = scaler.fit_transform(data)

print("\nData Scaling Completed")

# ----------------------------------------------------------
# Step 4: Find Best K using Elbow Method
# ----------------------------------------------------------

wcss = []

# Try K values from 1 to 10
for i in range(1, 11):

    kmeans = KMeans(
        n_clusters=i,
        init='k-means++',
        random_state=42
    )

    kmeans.fit(scaled_data)

    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure(figsize=(8, 5))

plt.plot(range(1, 11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")

plt.grid(True)

plt.show()

# ----------------------------------------------------------
# Step 5: Create K-Means Model
# ----------------------------------------------------------

# Choose K = 3
kmeans = KMeans(
    n_clusters=3,
    init='k-means++',
    random_state=42
)

# Train Model
y_kmeans = kmeans.fit_predict(scaled_data)

print("\nK-Means Model Trained Successfully")

# ----------------------------------------------------------
# Step 6: Add Cluster Labels
# ----------------------------------------------------------

data['Cluster'] = y_kmeans

print("\nCluster Assignment:\n")

print(data.head())

# ----------------------------------------------------------
# Step 7: Visualize Clusters
# ----------------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    scaled_data[y_kmeans == 0, 0],
    scaled_data[y_kmeans == 0, 1],
    s=100,
    label='Cluster 1'
)

plt.scatter(
    scaled_data[y_kmeans == 1, 0],
    scaled_data[y_kmeans == 1, 1],
    s=100,
    label='Cluster 2'
)

plt.scatter(
    scaled_data[y_kmeans == 2, 0],
    scaled_data[y_kmeans == 2, 1],
    s=100,
    label='Cluster 3'
)

# Plot Centroids
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=300,
    marker='X',
    label='Centroids'
)

plt.title("K-Means Clustering")

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.legend()

plt.grid(True)

plt.show()

# ----------------------------------------------------------
# Step 8: Documentation
# ----------------------------------------------------------

print("\nDocumentation:")
print("This project implements the K-Means Clustering Algorithm")

print("\nSteps Performed:")
print("1. Loaded Iris Dataset")
print("2. Standardized the data")
print("3. Used Elbow Method to choose K")
print("4. Trained K-Means model")
print("5. Assigned clusters")
print("6. Visualized clusters")

print("\nObservation:")
print("K-Means successfully grouped similar data points")
print("into different clusters.")