from som_lab import load_iris, train_som, evaluate, node_species
import numpy as np

# Load data
X, Xz, y = load_iris()
print("X shape:", X.shape)
print("y unique:", np.unique(y))
print("y counts:")
for label in ["setosa", "versicolor", "virginica"]:
    print(f"  {label}: {np.sum(y == label)}")

# Identify setosa samples
setosa_mask = y == "setosa"
print("Setosa count:", np.sum(setosa_mask))
print("Non-setosa count:", np.sum(~setosa_mask))

# Get setosa sample indices
setosa_indices = np.where(setosa_mask)[0]
print("Setosa indices:", setosa_indices)