from som_lab import load_iris, train_many, evaluate_many

X, Xz, y = load_iris()
# Test sigma=(0.5, 0.8) vs sigma=(3.0, 0.5)
# with 200 seeds to get reliable statistics
ws, = train_many(Xz, seeds=range(200), sigma=(0.5, 0.8), rows=8, cols=5, steps=10000, alpha=(0.5, 0.01), seed=42)
m = evaluate_many(Xz, ws, y, 8, 5)
print("sigma=(0.5, 0.8): QE =", m["qe"].mean(), "TE =", m["te"].mean(), "nodes_used =", m["nodes_used"], "purity =", m["purity"].mean())