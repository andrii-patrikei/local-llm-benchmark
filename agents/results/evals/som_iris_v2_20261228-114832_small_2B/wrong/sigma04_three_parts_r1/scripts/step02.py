from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)
print("Baseline (seed 42):", {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})

# New experiment: sigma=0.4 instead of 0.5
W4, info4 = train_som(Xz, seed=42, sigma=(3.0, 0.4))
m4 = evaluate(Xz, W4, y, 8, 5)
print("New (sigma=0.4):", {k: round(v, 4) if isinstance(v, float) else v for k, v in m4.items()})

# Compare metrics
print("\nComparison:")
print("QE: baseline={}, new={}".format(round(m["qe"], 4), round(m4["qe"], 4)))
print("TE: baseline={}, new={}".format(round(m["te"], 4), round(m4["te"], 4)))
print("Nodes used: baseline={}, new={}".format(m["nodes_used"], m4["nodes_used"]))