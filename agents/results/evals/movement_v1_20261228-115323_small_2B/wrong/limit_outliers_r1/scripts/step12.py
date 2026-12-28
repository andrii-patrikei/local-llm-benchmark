import numpy as np
from movement_lab import load, classical_map, score

# Load data properly
data = np.load("movement_dev.npz")
X_rqa, y_rqa, child_rqa = data['X_rqa'], data['y'], data['child']

print("=== Baseline (no range limit) ===")
result = score(classical_map, seeds=range(5))
print(f"Baseline (seeds 0-4): {result}")
print(f"Mean: {result['mean']}")

print("\n=== With range [-3,3] ===")
result_range = score(classical_map, seeds=range(5), sets=["rqa", "autocorr", "spectr", "mix", "tsfresh"])
print(f"With range [-3,3]: {result_range}")
print(f"Mean: {result_range['mean']}")

print("\n=== Difference ===")
diff = result['mean'] - result_range['mean']
print(f"Difference: {diff}")
print(f"Difference >= 3? {diff >= 3}")