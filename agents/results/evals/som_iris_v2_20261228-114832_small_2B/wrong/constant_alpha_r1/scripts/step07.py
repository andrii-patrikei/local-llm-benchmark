from som_lab import load_iris, train_many, evaluate_many

X, Xz, y = load_iris()

m_decay = evaluate_many(Xz, train_many(Xz, seeds=range(500), alpha=(0.5, 0.01), sigma=(3.0, 0.5)), y, 8, 5)
m_const = evaluate_many(Xz, train_many(Xz, seeds=range(500), alpha=(0.05, 0.05), sigma=(3.0, 0.5)), y, 8, 5)

print("TE mean (500 seeds, decay):", m_decay["te"].mean())
print("TE mean (500 seeds, const):", m_const["te"].mean())
print("TE diff (500 seeds):", m_const["te"].mean() - m_decay["te"].mean())
print("TE SD (500 seeds, const):", m_const["te"].std())
print("TE SD (500 seeds, decay):", m_decay["te"].std())