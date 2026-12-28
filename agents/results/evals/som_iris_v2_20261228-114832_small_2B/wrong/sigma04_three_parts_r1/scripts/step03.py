from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)
print("Baseline (seed 42):", {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()})

# Test with multiple seeds to get reliable means
seeds = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70]
Ws = train_many(Xz, seeds, sigma=(3.0, 0.4))
m4 = evaluate_many(Xz, Ws, y, 8, 5)

print("\nWith 25 seeds (sigma=0.4):")
print("QE: min={}, max={}, mean={:.4f}, std={:.4f}".format(
    m4["qe"].min(), m4["qe"].max(), m4["qe"].mean(), m4["qe"].std()))
print("TE: min={}, max={}, mean={:.4f}, std={:.4f}".format(
    m4["te"].min(), m4["te"].max(), m4["te"].mean(), m4["te"].std()))
print("Nodes used: min={}, max={}, mean={}".format(
    m4["nodes_used"].min(), m4["nodes_used"].max(), m4["nodes_used"].mean()))