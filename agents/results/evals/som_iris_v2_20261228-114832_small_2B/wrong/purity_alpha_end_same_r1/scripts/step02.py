from som_lab import load_iris, train_som, evaluate

X, Xz, y = load_iris()

# Baseline: alpha=(0.5, 0.01), sigma=(3.0, 0.5)
W1, _ = train_som(Xz, seed=42, alpha=(0.5, 0.01), sigma=(3.0, 0.5))
m1 = evaluate(Xz, W1, y, 8, 5)
print(f"Baseline (alpha=(0.5, 0.01)): QE={m1['qe']:.4f}, TE={m1['te']:.4f}, Purity={m1['purity']:.4f}")

# Modified: alpha=(0.5, 0.1), sigma=(3.0, 0.5)
W2, _ = train_som(Xz, seed=42, alpha=(0.5, 0.1), sigma=(3.0, 0.5))
m2 = evaluate(Xz, W2, y, 8, 5)
print(f"Modified (alpha=(0.5, 0.1)): QE={m2['qe']:.4f}, TE={m2['te']:.4f}, Purity={m2['purity']:.4f}")

print(f"Mean Purity difference: {m2['purity'] - m1['purity']:.6f}")