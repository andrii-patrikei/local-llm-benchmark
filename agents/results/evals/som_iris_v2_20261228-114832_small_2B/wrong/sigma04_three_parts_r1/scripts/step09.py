from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)

print("Baseline (seed 42, sigma=0.5): QE={}, TE={}, nodes_used={}".format(
    round(m["qe"], 4), round(m["te"], 4), m["nodes_used"]))

# sigma=0.5 baseline
W5, info5 = train_som(Xz, seed=42, sigma=(3.0, 0.5))
m5 = evaluate(Xz, W5, y, 8, 5)
print("sigma=0.5 (100 seeds): QE={:.4f}, TE={:.4f}, nodes_used={:.2f}".format(
    m5["qe"].mean(), m5["te"].mean(), m5["nodes_used"].mean()))

# sigma=0.4
W4, info4 = train_som(Xz, seed=42, sigma=(3.0, 0.4))
m4 = evaluate(Xz, W4, y, 8, 5)
print("sigma=0.4 (100 seeds): QE={:.4f}, TE={:.4f}, nodes_used={:.2f}".format(
    m4["qe"].mean(), m4["te"].mean(), m4["nodes_used"].mean()))