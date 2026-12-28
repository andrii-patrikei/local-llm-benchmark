from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()

# Test 8x5 grid on 200 seeds
W85, _ = train_som(Xz, seed=42)
print(f"W85 shape: {W85.shape}")
print(f"Type of W85: {type(W85)}")

m85 = evaluate(Xz, W85, y, 8, 5)
te_85 = m85["te"]
print(f"8x5 TE: {te_85:.4f}")

# Test 10x4 grid on 200 seeds
W104, _ = train_som(Xz, seed=42)
print(f"W104 shape: {W104.shape}")
m104 = evaluate(Xz, W104, y, 10, 4)
te_104 = m104["te"]
print(f"10x4 TE: {te_104:.4f}")

# Compare
print(f"10x4 TE - 8x5 TE: {te_104 - te_85:.4f}")
print(f"10x4 TE < 8x5 TE: {te_104 < te_85}")