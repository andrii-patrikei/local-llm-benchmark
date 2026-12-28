import numpy as np
from som_lab import load_iris, initial_weights, distances, quantisation_error

# Test initial_weights with different init types
Xz, y = load_iris()
print("Xz shape:", Xz.shape)
print("Xz mean:", Xz.mean())

# Test with init="data" - this should work
n_nodes = 40
seed = 42
rng = np.random.default_rng(seed)
init_rows = rng.integers(0, Xz.shape[0], size=n_nodes)
print("init_rows shape:", init_rows.shape)
print("init_rows[0]:", init_rows[0])

W0 = Xz[init_rows].astype(float)
print("W0 shape:", W0.shape)
print("W0[0]:", W0[0])