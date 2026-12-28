from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many

X, Xz, y = load_iris()

# Test 8x5 grid on 200 seeds - unpack correctly
W85_list, _ = train_som(Xz, seed=42)
W85 = W85_list[0]
m85 = evaluate_many(Xz, W85, y, 8, 5)
te_85 = m85["te"]
print(f"8x5 TE mean over 200 seeds: {te_85:.4f}")

# Test 10x4 grid on 200 seeds
W104_list, _ = train_som(Xz, seed=42)
W104 = W104_list[0]
m104 = evaluate_many(Xz, W104, y, 10, 4)
te_104 = m104["te"]
print(f"10x4 TE mean over 200 seeds: {te_104:.4f}")

# Compare
print(f"10x4 TE - 8x5 TE: {te_104 - te_85:.4f}")
print(f"10x4 TE < 8x5 TE: {te_104 < te_85}")