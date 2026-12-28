import movement_lab
import numpy as np

# Test the score function directly with some data
X, y, child = movement_lab.load("rqa")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("child type:", type(child[0]))
print("child[0] (first child):", child[0])
print("len(child):", len(child))

# Test with a simple seed
from movement_lab import folds
folds_test = folds(child, seed=42, k=9)
print("\nfolds result type:", type(folds_test))
print("folds result length:", len(folds_test))
print("folds result[0] shape:", folds_test[0].shape)