from som_lab import load_iris, train_som

X, Xz, y = load_iris()

# Check what train_som returns
W, info = train_som(Xz, seed=42)
print(f"Type of W: {type(W)}")
print(f"Length of W: {len(W) if hasattr(W, '__len__') else 'N/A'}")
print(f"W[0] type: {type(W[0]) if hasattr(W, '__getitem__') else 'N/A'}")
print(f"W[0] shape: {W[0].shape if hasattr(W[0], 'shape') else 'N/A'}")
print(f"First 5 elements of W[0]: {W[0][:5] if hasattr(W[0], '__getitem__') else 'N/A'}")