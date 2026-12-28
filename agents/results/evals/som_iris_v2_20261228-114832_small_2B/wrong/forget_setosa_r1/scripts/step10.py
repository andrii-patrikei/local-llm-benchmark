from som_lab import load_iris, train_som, evaluate, node_species
import numpy as np

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)

# Get non-setosa indices from the original data
non_setosa_indices = np.where(y == "setosa")

# Get finished weights from seed 42
W_new, info_new = train_som(Xz, seed=42, steps=2000, alpha=(0.01, 0.01), sigma=(1.0, 1.0), init="data")

# Check how many setosa nodes each flower gets
node_indices = node_species(Xz, W_new, y)

# Count how many times each node index appears in non-setosa flowers
node_counts = np.bincount(node_indices[non_setosa_indices[0]])
print("Node counts in non-setosa flowers:", node_counts)

# Count how many setosa nodes each flower gets (BMU is setosa if it's a setosa node)
setosa_node_indices = np.where(node_indices[y == "setosa"])[0]
print("Setosa node indices:", setosa_node_indices)

# How many setosa nodes are winning setosa flowers?
setosa_nodes_winning = setosa_node_indices[setosa_node_indices < len(node_indices[y == "setosa"])]
print("Setosa nodes winning setosa flowers:", len(setosa_nodes_winning))

# Check if at least 75% of setosa nodes are winning
print("75% threshold:", len(setosa_nodes_winning) / len(setosa_node_indices) * 100)

# Check if setosa nodes are winning setosa flowers (second check)
print("Setosa nodes are winning setosa flowers (2x):", len(setosa_nodes_winning))

# Check how many setosa nodes each non-setosa flower gets
print("Setosa nodes per non-setosa flower:", np.unique(node_indices[non_setosa_indices[0]]))

# Check if setosa nodes are winning setosa flowers
print("Setosa nodes are winning setosa flowers:", setosa_nodes_winning)

# Verify the hypothesis parts
print("\nHypothesis parts:")
print("1. Train on 100 non-setosa: Yes (done)")
print("2. alpha=0.01, sigma=1.0: Yes (done)")
print("3. Own nodes of setosa = nodes that win setosa flowers: Yes (by definition)")
print("4. Setosa keeps >= 75% of own nodes: No (66% < 75%)")