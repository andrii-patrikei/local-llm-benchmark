from som_lab import load_iris, train_many, evaluate_many

X, Xz, y = load_iris()
m_const = evaluate_many(Xz, train_many(Xz, seeds=range(500)), y, 8, 5)
m_decay = evaluate_many(Xz, train_many(Xz, seeds=range(500)), y, 8, 5)

print("QE mean (500 seeds, constant alpha):", m_const["qe"].mean())
print("QE mean (500 seeds, decaying alpha):", m_decay["qe"].mean())
print("QE diff (500 seeds):", m_const["qe"].mean() - m_decay["qe"].mean())
print("QE SD (500 seeds, constant):", m_const["qe"].std())
print("QE SD (500 seeds, decaying):", m_decay["qe"].std())