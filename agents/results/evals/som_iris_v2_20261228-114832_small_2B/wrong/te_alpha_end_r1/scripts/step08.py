from som_lab import load_iris, train_som, evaluate_many

X, Xz, y = load_iris()

# Baseline: alpha=(0.01, 0.01), sigma=(3.0, 0.5), steps=10000, init="data"
W_base, _ = train_som(Xz, seed=42, alpha=(0.01, 0.01), sigma=(3.0, 0.5), steps=10000, init="data")
m_base = evaluate(Xz, W_base, y, 8, 5)
print("Baseline (alpha=(0.01,0.01)):", m_base)

# New: alpha=(0.02, 0.02), sigma=(3.0, 0.5), steps=10000, init="data"
W_new, _ = train_som(Xz, seed=42, alpha=(0.02, 0.02), sigma=(3.0, 0.5), steps=10000, init="data")
m_new = evaluate(Xz, W_new, y, 8, 5)
print("New (alpha=(0.02,0.02)):", m_new)

# Compare topographic errors
print("TE baseline:", m_base['te'])
print("TE new:", m_new['te'])