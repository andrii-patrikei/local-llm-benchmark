from som_lab import load_iris, train_som, evaluate, node_species

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
print("Finished weights shape:", W.shape)
print("Finished weights (first 5):", W[:5])

# Get non-setosa flowers (100 of them)
non_setosa_indices = np.where(y == "setosa")
print("Non-setosa count:", len(non_setosa_indices[0]))
print("Non-setosa indices:", non_setosa_indices[0][:10])

# Train on non-setosa for 2000 steps
W_new, info_new = train_som(Xz, seed=42, steps=2000, alpha=(0.01, 0.01), sigma=(1.0, 1.0), init="data")
print("New weights shape:", W_new.shape)
print("New QE:", evaluate(Xz, W_new, y, 8, 5)["qe"])
print("New TE:", evaluate(Xz, W_new, y, 8, 5)["te"])
print("New nodes used:", evaluate(Xz, W_new, y, 8, 5)["nodes_used"])
print("New purity:", evaluate(Xz, W_new, y, 8, 5)["purity"])

# Check how many setosa nodes each flower gets
node_indices = node_species(Xz, W_new, y)
print("Node indices for non-setosa:", node_indices[non_setosa_indices[0]])
print("Unique node indices for non-setosa:", np.unique(node_indices[non_setosa_indices[0]]))