from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many, node_species

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
print("Baseline info:", info["W0"].shape)
print("Baseline QE:", evaluate(Xz, W, y, 8, 5)["qe"])
print("Baseline TE:", evaluate(Xz, W, y, 8, 5)["te"])
print("Baseline nodes used:", evaluate(Xz, W, y, 8, 5)["nodes_used"])
print("Baseline purity:", evaluate(Xz, W, y, 8, 5)["purity"])