from som_lab import load_iris, train_som
import numpy as np

X, Xz, y = load_iris()
W, _ = train_som(Xz, seed=42)

d2_euclidean = ((Xz[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)
print(type(d2_euclidean))
print(d2_euclidean.shape)
print(d2_euclidean.min())
print(d2_euclidean.max())