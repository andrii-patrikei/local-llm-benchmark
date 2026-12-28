import numpy as np
from movement_lab import load, score, standardize, folds
X, y, child = load("movement_dev.npz")
print("shape", X.shape, "y unique", np.unique(y))
print("child", child)
print("folds rqa seed1", folds("rqa", 1))
print("folds rqa seed2", folds("rqa", 2))
print("folds rqa seed3", folds("rqa", 3))
