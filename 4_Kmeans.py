# Implementation of K-means clustering algorithm for given data points 
# Points: (2,10), (2,5), (8,4), (5,8), (7,5), (6,4), (1,2), (4,9).

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Step 1: Define the data points
data = np.array([
    [2, 10],
    [2, 5],
    [8, 4],
    [5, 8],
    [7, 5],
    [6, 4],
    [1, 2],
    [4, 9]
])

# Step 2: Apply K-means clustering with 2 clusters
kmeans = KMeans(n_clusters=2, random_state=42)
labels = kmeans.fit_predict(data)
centroids = kmeans.cluster_centers_

# Step 3: Visualize the clusters
plt.figure(figsize=(6, 5))
for i in range(2):
    cluster_points = data[labels == i]
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1], label=f'Cluster {i+1}')
plt.scatter(centroids[:, 0], centroids[:, 1], c='black', marker='X', s=100, label='Centroids')
plt.title('K-Means Clustering (2 Clusters)')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()