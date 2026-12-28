from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many, distances, quantisation_error, topographic_error, purity

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)
print("Baseline (seed 42, alpha=(0.5,0.01)):", m)
expected = {"qe": 0.3706, "te": 0.0267, "nodes_used": 35, "purity": 0.9667}
print("Expected:", expected)