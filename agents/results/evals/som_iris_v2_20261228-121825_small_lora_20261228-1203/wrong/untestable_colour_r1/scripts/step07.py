import numpy as np
X = np.array([[0.1, 0.2, 0.3, 1.0], [2.5, 3.0, 2.0, 2.5]])
print("X[:,3]", X[:,3].min(), X[:,3].max(), X[:,3].mean())
print("X[:,4]", X[:,4].min(), X[:,4].max(), X[:,4].mean())
print("X[:,3] == X[:,4]?", (X[:,3] == X[:,4]).sum() != X[:,3].size)
