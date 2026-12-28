from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42, sigma=(3.0, 0.5))
m = evaluate(Xz, W, y, 8, 5)

print("sigma=0.5 (seed 42): QE={}, TE={}, nodes_used={}".format(
    round(m["qe"], 4), round(m["te"], 4), m["nodes_used"]))

# Test with 100 seeds for more reliable means
seeds = list(range(100))
Ws = train_many(Xz, seeds, sigma=(3.0, 0.5))
m5 = evaluate_many(Xz, Ws, y, 8, 5)

print("sigma=0.5 (100 seeds): QE={:.4f}, TE={:.4f}, nodes_used={:.2f}".format(
    m5["qe"].mean(), m5["te"].mean(), m5["nodes_used"].mean()))