import numpy as np
from movement_lab import load, classical_map, score

# Load data properly
data = np.load("movement_dev.npz")
X_rqa, y_rqa, child_rqa = data['X_rqa'], data['y'], data['child']

print(f"X_rqa shape: {X_rqa.shape}")
print(f"y_rqa shape: {y_rqa.shape}")
print(f"child_rqa length: {len(child_rqa)}")

# Test baseline
result = score(classical_map, seeds=(1,))
print(f"Baseline (seed 1) result: {result}")
print(f"Mean: {result['mean']}")