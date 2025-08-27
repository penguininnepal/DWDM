# Write a python program to implement K-means Clustering algorithm. 
# Generate 1000 random 2D data points in the range 0-200 randomly. Divide data points into 4 clusters.

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Step 1: Generate 1000 random 2D data points in the range 0–200
np.random.seed(42)  # For reproducibility
data = np.random.uniform(0, 200, size=(1000, 2))

# Step 2: Apply K-means clustering with 4 clusters
kmeans = KMeans(n_clusters=4, random_state=42)
kmeans.fit(data)
labels = kmeans.labels_
centroids = kmeans.cluster_centers_

# Step 3: Visualize the clusters
plt.figure(figsize=(8, 6))
for i in range(4):
    cluster_points = data[labels == i]
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1], label=f'Cluster {i+1}')
plt.scatter(centroids[:, 0], centroids[:, 1], c='black', marker='X', s=100, label='Centroids')
plt.title('K-Means Clustering of Random 2D Points')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()