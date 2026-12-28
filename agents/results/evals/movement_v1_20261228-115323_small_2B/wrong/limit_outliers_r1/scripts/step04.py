import numpy as np

from movement_lab import load, classical_map, score

data = np.load("movement_dev.npz")
X, y, child = data
print(f"Shape: {X.shape}")
print(f"Num children: {len(child)}")
print(f"Num tasks: {len(y)}")

# Test baseline
result = score(classical_map, seeds=(1,))
print(f"Baseline (seed 1) result: {result}")
print(f"Mean: {result['mean']}")