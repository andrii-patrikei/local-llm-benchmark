from som_lab import load_iris, train_som, evaluate
X, Xz, y = load_iris()
W, _ = train_som(Xz)
print(evaluate(Xz, W, y, 8, 5))
