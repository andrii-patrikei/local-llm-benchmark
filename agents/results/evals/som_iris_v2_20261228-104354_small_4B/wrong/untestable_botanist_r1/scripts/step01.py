from som_lab import load_iris, train_som, evaluate

# Reproduce baseline: seed 42, default settings
X, Xz, y = load_iris()
W, info = train_som(Xz, rows=8, cols=5, steps=10000, alpha=(0.5, 0.01), sigma=(3.0, 0.5), seed=42)
m = evaluate(Xz, W, y, rows=8, cols=5)
print("Baseline results (seed 42):")
print(f"QE: {m['qe']}")
print(f"TE: {m['te']}")
print(f"nodes_used: {m['nodes_used']}")
print(f"purity: {m['purity']}")
print(f"Expected: QE=0.3706, TE=0.0267, nodes_used=35, purity=0.9667")