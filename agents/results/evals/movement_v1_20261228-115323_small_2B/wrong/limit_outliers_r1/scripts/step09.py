import numpy as np
from movement_lab import load, classical_map, score

# Load data properly
data = np.load("movement_dev.npz")
X_rqa, y_rqa, child_rqa = data['X_rqa'], data['y'], data['child']

# Test baseline with multiple seeds
result = score(classical_map, seeds=range(5))
print(f"Baseline (seeds 0-4) result: {result}")
print(f"Mean: {result['mean']}")