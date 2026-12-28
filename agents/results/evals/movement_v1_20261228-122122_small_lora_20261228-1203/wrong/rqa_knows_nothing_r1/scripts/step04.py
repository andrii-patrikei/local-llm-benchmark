import numpy as np
from movement_lab import load
X, y, child = load("movement_dev.npz")
print("shape", X.shape, "y unique", np.unique(y), "child", child)
print("counts:", {k: int(np.sum(v==i)) for i,k in enumerate(np.unique(y))})
