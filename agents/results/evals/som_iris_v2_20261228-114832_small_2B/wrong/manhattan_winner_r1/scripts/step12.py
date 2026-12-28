from som_lab import load_iris, train_som, evaluate
import numpy as np

def distances_manhattan(Xz, W):
    """Manhattan distance (L1 norm), same shape as original distances."""
    return ((Xz[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)

# First, train SOM with Euclidean distance to get W
X, Xz, y = load_iris()
W_euclidean, _ = train_som(Xz, seed=42)

# Train a new map with Manhattan distance
W_mah, _ = train_som(Xz, seed=42, init="data")

# Evaluate with both distance functions
m_euclidean = evaluate(Xz, W_euclidean, y, 8, 5)
m_mah = evaluate(Xz, W_mah, y, 8, 5)

print("Euclidean purity:", m_euclidean["purity"])
print("Manhattan purity:", m_mah["purity"])
print("Purity difference:", m_mah["purity"] - m_euclidean["purity"])

# Check node assignments
nodes_euclidean = np.argmin(distances(Xz, W_euclidean), axis=1)
nodes_mah = np.argmin(distances_manhattan(Xz, W_mah), axis=1)
print("Nodes used (Euclidean):", np.unique(nodes_euclidean).size)
print("Nodes used (Manhattan):", np.unique(nodes_mah).size)