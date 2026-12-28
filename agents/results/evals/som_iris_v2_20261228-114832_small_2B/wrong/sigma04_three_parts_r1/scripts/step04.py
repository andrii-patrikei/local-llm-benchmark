from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)

# Test with 100 seeds for more reliable means
seeds = list(range(100))
Ws = train_many(Xz, seeds, sigma=(3.0, 0.4))
m4 = evaluate_many(Xz, Ws, y, 8, 5)

print("With 100 seeds (sigma=0.4):")
print("QE: mean={:.4f}, std={:.4f}".format(m4["qe"].mean(), m4["qe"].std()))
print("TE: mean={:.4f}, std={:.4f}".format(m4["te"].mean(), m4["te"].std()))
print("Nodes used: mean={:.2f}, mean_{min}={:.2f}, mean_{max}={:.2f}".format(
    m4["nodes_used"].mean(), m4["nodes_used"].min(), m4["nodes_used"].max()))