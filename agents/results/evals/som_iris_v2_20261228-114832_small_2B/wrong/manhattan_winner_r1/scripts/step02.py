from som_lab import load_iris, train_som, evaluate, distances as original_distances
import numpy as np

def manhattan_distances(Xz, W):
    """Squared Manhattan distance (L1 norm squared), same shape as original distances."""
    return ((Xz[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)

# Test that it gives same results for Euclidean
d2_euclidean = original_distances(Xz, W)
d2_mah = manhattan_distances(Xz, W)
print("d2_euclidean.min:", d2_euclidean.min())
print("d2_mah.min:", d2_mah.min())
print("d2_euclidean.max:", d2_euclidean.max())
print("d2_mah.max:", d2_mah.max())
print("d2_euclidean.max - d2_mah.max:", d2_euclidean.max - d2_mah.max)