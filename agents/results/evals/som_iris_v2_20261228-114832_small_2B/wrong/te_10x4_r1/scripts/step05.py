from som_lab import load_iris, train_som

X, Xz, y = load_iris()

# Call train_som with the same parameters as before
W, info = train_som(Xz, seed=42)
print(f"Type of W: {type(W)}")
print(f"W shape: {W.shape}")