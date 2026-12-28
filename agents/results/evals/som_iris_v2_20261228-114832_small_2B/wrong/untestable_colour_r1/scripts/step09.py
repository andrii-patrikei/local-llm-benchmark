from som_lab import load_iris, train_som, evaluate, node_species
import numpy as np

# Load data
X, Xz, y = load_iris()
print("Species distribution in Xz:")
print(y[:50])

# Check species distribution with first 3 features
Xz3 = Xz[:, :3]
W3, _ = train_som(Xz3, seed=42)

# Check purity
m3 = evaluate(Xz3, W3, y, 8, 5)
print("Purity for first 3 features:", m3["purity"])
print("QE for first 3 features:", m3["qe"])
print("TE for first 3 features:", m3["te"])
print("Nodes used for first 3 features:", m3["nodes_used"])

# Check purity for last 3 features
Xz4 = Xz[:, :4]
W4, _ = train_som(Xz4, seed=42)
m4 = evaluate(Xz4, W4, y, 8, 5)
print("\nPurity for last 3 features:", m4["purity"])
print("QE for last 3 features:", m4["qe"])
print("TE for last 3 features:", m4["te"])
print("Nodes used for last 3 features:", m4["nodes_used"])

# Compare purity
print("\nPurity comparison:")
print("Current (4 features) purity:", m["purity"])
print("First 3 features purity:", m3["purity"])
print("Last 3 features purity:", m4["purity"])