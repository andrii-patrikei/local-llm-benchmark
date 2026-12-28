import numpy as np
from som_lab import load_iris, train_som, evaluate, distances, node_species

X, Xz, y = load_iris()
non_setosa_indices = np.where(y != 'setosa')[0]

# Train on non-setosa flowers with alpha=0.013, sigma=1.0, 2000 steps
Ws, info = train_som(Xz, seed=42, rows=8, cols=5, steps=2000, alpha=(0.013, 0.01),
              sigma=(1.0, 0.5), init="data", init_scale=0.05)

# Train on non-setosa flowers with alpha=0.013, sigma=1.0, 10000 steps
Ws2, info2 = train_som(Xz, seed=42, rows=8, cols=5, steps=10000, alpha=(0.013, 0.01),
              sigma=(1.0, 0.5), init="data", init_scale=0.05)

print(f"Sample indices for 2000 steps (first 10): {info['sample_idx'][:10]}")
print(f"Sample indices for 10000 steps (first 10): {info2['sample_idx'][:10]}")

# Check if BMU assignments are the same
print(f"\nBMU assignments for 2000 steps (first 10): {info['bmus'][:10]}")
print(f"BMU assignments for 10000 steps (first 10): {info2['bmus'][:10]}")