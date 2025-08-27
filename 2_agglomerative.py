# Divide the following points into two quarters using an agglomerative algorithm. 
# Points: [2,10], [2,5], [8,4], [5,8], [7,5], [6,4]

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering

# Step 1: Define the data points
points = np.array([[2,10], [2,5], [8,4], [5,8], [7,5], [6,4]])

# Step 2: Apply Agglomerative Clustering with 2 clusters
agglo = AgglomerativeClustering(n_clusters=2, linkage='ward')
labels = agglo.fit_predict(points)

# Step 3: Visualize the clusters
plt.figure(figsize=(6, 5))
for i in range(2):
    cluster_points = points[labels == i]
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1], label=f'Cluster {i+1}')
plt.title('Agglomerative Clustering (2 Clusters)')
plt.xlabel('X')
plt.ylabel('Y')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()