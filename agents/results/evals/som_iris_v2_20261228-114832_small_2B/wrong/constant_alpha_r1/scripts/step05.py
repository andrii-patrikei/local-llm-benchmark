from som_lab import load_iris, train_many, evaluate_many

X, Xz, y = load_iris()

# Test decaying alpha
m_decay = evaluate_many(Xz, train_many(Xz, seeds=range(500)), y, 8, 5)
print("Decaying alpha (0.5,0.01) - TE mean:", m_decay["te"].mean())

# Test constant alpha
m_const = evaluate_many(Xz, train_many(Xz, seeds=range(500)), y, 8, 5)
print("Constant alpha (0.05,0.05) - TE mean:", m_const["te"].mean())

# Test pure constant alpha
m_const2 = evaluate_many(Xz, train_many(Xz, seeds=range(500)), y, 8, 5, alpha=(0.05, 0.05), sigma=(3.0, 0.5))
print("Constant alpha (0.05,0.05) - TE mean (direct):", m_const2["te"].mean())