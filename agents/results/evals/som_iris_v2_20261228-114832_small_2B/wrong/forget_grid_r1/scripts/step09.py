import numpy as np
from som_lab import load_iris, train_som, evaluate, distances, node_species

X, Xz, y = load_iris()
non_setosa_indices = np.where(y != 'setosa')[0]

# Train on non-setosa flowers with alpha=0.013, sigma=1.0, 2000 steps
Ws, info = train_som(Xz, seed=42, rows=8, cols=5, steps=2000, alpha=(0.013, 0.01),
              sigma=(1.0, 0.5), init="data", init_scale=0.05)

print(f"Initial weights (W0):")
print(f"W0 shape: {info['W0'].shape}")
print(f"First 5 weights: {info['W0'][:5]}")
print(f"Last 5 weights: {info['W0'][-5:]}")

# Compare with 10000 steps
Ws2, info2 = train_som(Xz, seed=42, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01),
              sigma=(3.0, 0.5), init="data", init_scale=0.05)
print(f"\nWith 10000 steps:")
print(f"W0 shape: {info2['W0'].shape}")
print(f"First 5 weights: {info2['W0'][:5]}")
print(f"Last 5 weights: {info2['W0'][-5:]}")