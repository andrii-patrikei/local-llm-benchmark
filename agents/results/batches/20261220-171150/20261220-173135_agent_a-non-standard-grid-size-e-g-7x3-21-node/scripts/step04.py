import numpy as np
from som_lab import load_iris, train_som, evaluate
X, Xz, y = load_iris()
nu = []
for s in range(10, 20):
    W, info = train_som(Xz, rows=7, cols=3, seed=s)
    nu.append(evaluate(Xz, W, y, rows=7, cols=3)['nodes_used'])
nu = np.array(nu)
print("7x3 seeds 10-19 nodes_used:", list(nu), f"mean={nu.mean():.2f}, min={nu.min()}")
print("all > 14.7:", bool((nu > 14.7).all()), "all frac > 0.875:", bool((nu/21 > 0.875).all()))