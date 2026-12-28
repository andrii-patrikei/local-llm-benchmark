import numpy as np
from movement_lab import load, classical_map, score

# Load data properly
data = np.load("movement_dev.npz")
X_rqa, y_rqa, child_rqa = data['X_rqa'], data['y'], data['child']

# Test classical_map with range limit (-3 to 3)
classical_map_with_limit = lambda Z, Zte: classical_map(Z, Zte, seed=1)
result = score(classical_map_with_limit, seeds=range(5), sets=["rqa", "autocorr", "spectr", "mix", "tsfresh"])
print(f"classical_map with range [-3,3] (seeds 0-4): {result}")
print(f"Mean: {result['mean']}")