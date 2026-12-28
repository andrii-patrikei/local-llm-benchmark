from som_lab import load_iris, train_som, evaluate

X, Xz, y = load_iris()
W, info = train_som(Xz, seed=42)
m = evaluate(Xz, W, y, 8, 5)
print("Baseline (seed 42):", m)