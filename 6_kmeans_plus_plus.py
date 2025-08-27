# Write a python program to implement k-means++ clustering algorithm.
# Generate 1000 2D data points in the arnge 0-200 randomly. Divide data points into 4 clusters.

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Step 1: Generate 1000 random 2D data points in the range [0, 200]
np.random.seed(42)  # For reproducibility
data = np.random.uniform(0, 200, size=(1000, 2))

# Step 2: Apply K-Means++ clustering with 4 clusters
kmeans_plus = KMeans(n_clusters=4, init='k-means++', random_state=42)
labels = kmeans_plus.fit_predict(data)
centroids = kmeans_plus.cluster_centers_

# Step 3: Visualize the clusters
plt.figure(figsize=(8, 6))
for i in range(4):
    cluster_points = data[labels == i]
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1], label=f'Cluster {i+1}')
plt.scatter(centroids[:, 0], centroids[:, 1], c='black', marker='X', s=100, label='Centroids')
plt.title('K-Means++ Clustering (4 Clusters)')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()