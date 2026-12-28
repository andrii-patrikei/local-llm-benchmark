from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)

print("Baseline (seed 42, sigma=0.5): QE={}, TE={}, nodes_used={}".format(
    round(m["qe"], 4), round(m["te"], 4), m["nodes_used"]))

# sigma=0.5 baseline with 100 seeds
seeds = list(range(100))
Ws5 = train_many(Xz, seeds, sigma=(3.0, 0.5))
m5 = evaluate_many(Xz, Ws5, y, 8, 5)
print("sigma=0.5 (100 seeds): QE={:.4f}, TE={:.4f}, nodes_used={:.2f}".format(
    m5["qe"].mean(), m5["te"].mean(), m5["nodes_used"].mean()))

# sigma=0.4 with 100 seeds
seeds = list(range(100))
Ws4 = train_many(Xz, seeds, sigma=(3.0, 0.4))
m4 = evaluate_many(Xz, Ws4, y, 8, 5)
print("sigma=0.4 (100 seeds): QE={:.4f}, TE={:.4f}, nodes_used={:.2f}".format(
    m4["qe"].mean(), m4["te"].mean(), m4["nodes_used"].mean()))