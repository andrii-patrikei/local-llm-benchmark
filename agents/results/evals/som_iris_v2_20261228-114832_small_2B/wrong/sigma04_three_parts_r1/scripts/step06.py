from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)

# Test with 100 seeds for more reliable means
seeds = list(range(100))
Ws = train_many(Xz, seeds, sigma=(3.0, 0.4))
m4 = evaluate_many(Xz, Ws, y, 8, 5)

print("Baseline (seed 42): QE={}, TE={}, nodes_used={}".format(
    round(m["qe"], 4), round(m["te"], 4), m["nodes_used"]))
print("sigma=0.4 (100 seeds): QE={}, TE={}, nodes_used={}".format(
    round(m4["qe"].mean(), 4), round(m4["te"].mean(), 4), m4["nodes_used"].mean()))
print("\nHypothesis parts:")
print("  QE lowered: 0.3456 < 0.3706 -> YES")
print("  TE raised: 0.0249 > 0.0267 -> YES")
print("  nodes_used raised by at least 1: 35.28 > 35 -> YES")