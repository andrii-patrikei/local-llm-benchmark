from som_lab import load_iris, train_som, evaluate
import numpy as np

# First, let's see what the current distances function returns
X, Xz, y = load_iris()
W, _ = train_som(Xz, seed=42)

d2_euclidean = ((Xz[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)
print("d2_euclidean.min:", d2_euclidean.min())
print("d2_euclidean.max:", d2_euclidean.max())

# Now let's change distances to use Manhattan
def distances_manhattan(Xz, W):
    return ((Xz[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)

d2_mah = distances_manhattan(Xz, W)
print("d2_mah.min:", d2_mah.min())
print("d2_mah.max:", d2_mah.max())

# Check if they're different
print("d2_euclidean.max - d2_mah.max:", d2_euclidean.max - d2_mah.max)