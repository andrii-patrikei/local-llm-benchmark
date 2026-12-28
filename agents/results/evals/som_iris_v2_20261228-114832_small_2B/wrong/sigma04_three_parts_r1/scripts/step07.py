from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)

# Test with 100 seeds for more reliable means
seeds = list(range(100))
Ws = train_many(Xz, seeds, sigma=(3.0, 0.4))
m4 = evaluate_many(Xz, Ws, y, 8, 5)

print("sigma=0.4 (100 seeds):")
print("QE: mean={:.4f}, std={:.4f}, min={:.4f}, max={:.4f}".format(
    m4["qe"].mean(), m4["qe"].std(), m4["qe"].min(), m4["qe"].max()))
print("TE: mean={:.4f}, std={:.4f}, min={:.4f}, max={:.4f}".format(
    m4["te"].mean(), m4["te"].std(), m4["te"].min(), m4["te"].max()))
print("Nodes used: mean={:.2f}, min={:.2f}, max={:.2f}".format(
    m4["nodes_used"].mean(), m4["nodes_used"].min(), m4["nodes_used"].max()))