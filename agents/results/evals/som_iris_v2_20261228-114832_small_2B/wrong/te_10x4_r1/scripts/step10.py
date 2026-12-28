from som_lab import load_iris, train_som

X, Xz, y = load_iris()

# Test 8x5 grid on 200 seeds
W85_list, _ = train_som(Xz, seed=42)
print(f"W85_list type: {type(W85_list)}")
print(f"W85_list[0] type: {type(W85_list[0])}")
print(f"W85_list[0] shape: {W85_list[0].shape if hasattr(W85_list[0], 'shape') else 'N/A'}")