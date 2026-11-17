# Implement the K-Means clustering algorithm on a suitable dataset. Visualize the resulting clusters and evaluate the quality of clustering using the Silhouette Coefficient. Analyze and interpret the clustering results.

import matplotlib.pyplot as plt

from sklearn.cluster import KMeans

from sklearn.datasets import make_blobs

from sklearn.metrics import silhouette_score


X, y_true = make_blobs(n_samples=300, centers=4, cluster_std=0.60, random_state=42)


kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)

y_kmeans = kmeans.fit_predict(X)


silhouette_avg = silhouette_score(X, y_kmeans)

print(f"Silhouette Coefficient for K=4: {silhouette_avg:.4f}")


plt.figure(figsize=(8, 6))

plt.scatter(X[:, 0], X[:, 1], c=y_kmeans, s=50, cmap='viridis', label='Data Points')


centers = kmeans.cluster_centers_

plt.scatter(centers[:, 0], centers[:, 1], c='red', s=200, alpha=0.75, marker='X', label='Centroids')

plt.title(f'K-Means Clustering (Silhouette Score: {silhouette_avg:.4f})')

plt.xlabel('Feature 1')

plt.ylabel('Feature 2')

plt.legend()

plt.grid(True)

plt.show()
