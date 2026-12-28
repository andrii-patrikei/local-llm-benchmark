from som_lab import load_iris, train_som, evaluate, distances
import numpy as np

def manhattan_distances(Xz, W):
    return ((Xz[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)

X, Xz, y = load_iris()
W, _ = train_som(Xz, seed=42)

# Try calling distances
result = distances(Xz, W)
print("result type:", type(result))
print("result.min:", result.min())
print("result.max:", result.max())
print("result.max - result.min:", result.max - result.min)