from som_lab import load_iris, train_som

X, Xz, y = load_iris()

# Test basic training
print("Test 1: Basic training")
W1, info1 = train_som(Xz, seed=42, alpha=(0.5, 0.01), sigma=(3.0, 0.5))
print(f"W1 shape: {W1.shape}")
print(f"W1 dtype: {W1.dtype}")
print(f"info1['W0'] shape: {info1['W0'].shape}")

# Test with different alpha
print("\nTest 2: Training with alpha=(0.5, 0.1)")
W2, info2 = train_som(Xz, seed=42, alpha=(0.5, 0.1), sigma=(3.0, 0.5))
print(f"W2 shape: {W2.shape}")
print(f"W2 dtype: {W2.dtype}")