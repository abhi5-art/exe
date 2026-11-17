# Given a dataset of at least 6 multidimensional data points with 3 or more attributes, compute the cluster centroid and calculate the distance of each point from the centroid using Euclidean, Manhattan, and Minkowski (p = 3) measures. Compute pairwise Euclidean distances and display them as a lower triangular matrix. Identify the nearest and farthest points from the centroid and compare the distance measures.


import math

dataset = [
    [2, 4, 5],
    [3, 6, 8],
    [5, 2, 7],
    [1, 5, 4],
    [4, 7, 9],
    [6, 3, 2]
]

num_points = len(dataset)
num_attrs = len(dataset[0])

centroid = [0.0] * num_attrs
for point in dataset:
    for i in range(num_attrs):
        centroid[i] += point[i]

centroid = [val / num_points for val in centroid]
print(f"Cluster Centroid: {centroid}\n")

def euclidean(p1, p2):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(p1, p2)))

def manhattan(p1, p2):
    return sum(abs(x - y) for x, y in zip(p1, p2))

def minkowski(p1, p2, p=3):
    return (sum(abs(x - y) ** p for x, y in zip(p1, p2))) ** (1/p)

euclidean_dists = []
for i, point in enumerate(dataset):
    e_dist = euclidean(point, centroid)
    m_dist = manhattan(point, centroid)
    min_dist = minkowski(point, centroid, 3)
    euclidean_dists.append((i, e_dist))
    print(f"Point P{i+1} {point}:")
    print(f"  Euclidean: {e_dist:.4f}")
    print(f"  Manhattan: {m_dist:.4f}")
    print(f"  Minkowski (p=3): {min_dist:.4f}\n")

euclidean_dists.sort(key=lambda x: x[1])
nearest_idx, nearest_dist = euclidean_dists[0]
farthest_idx, farthest_dist = euclidean_dists[-1]

print(f"Nearest Point to Centroid: P{nearest_idx+1} {dataset[nearest_idx]} (Distance: {nearest_dist:.4f})")
print(f"Farthest Point from Centroid: P{farthest_idx+1} {dataset[farthest_idx]} (Distance: {farthest_dist:.4f})\n")

print("Pairwise Euclidean Distance Matrix (Lower Triangular):")
for i in range(num_points):
    row = []
    for j in range(i + 1):
        dist = euclidean(dataset[i], dataset[j])
        row.append(f"{dist:.2f}")
    print(" ".join(row))