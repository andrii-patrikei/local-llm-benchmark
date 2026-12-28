import numpy as np

# Simulate what som_lab does
n = 150
n_nodes = 40
seed = 42
rng = np.random.default_rng(seed)
init_rows = rng.integers(0, n, size=n_nodes)
print("init_rows type:", type(init_rows))
print("init_rows shape:", init_rows.shape)
print("init_rows dtype:", init_rows.dtype)
print("init_rows[0]:", init_rows[0])
print("np.array_equal(init_rows, init_rows):", np.array_equal(init_rows, init_rows))

# Try indexing
Xz = np.random.rand(n, 4)
print("Xz shape:", Xz.shape)

# This should work
W0 = Xz[init_rows].astype(float)
print("W0 shape:", W0.shape)