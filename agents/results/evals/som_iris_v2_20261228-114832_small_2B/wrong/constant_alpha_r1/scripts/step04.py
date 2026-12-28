from som_lab import load_iris, train_many, evaluate_many, distances

X, Xz, y = load_iris()
m_const = evaluate_many(Xz, train_many(Xz, seeds=range(1000)), y, 8, 5)
m_decay = evaluate_many(Xz, train_many(Xz, seeds=range(1000)), y, 8, 5)

print("QE mean (1000 seeds, constant):", m_const["qe"].mean())
print("QE mean (1000 seeds, decaying):", m_decay["qe"].mean())
print("QE diff (1000 seeds):", m_const["qe"].mean() - m_decay["qe"].mean())
print("QE SD (1000 seeds, constant):", m_const["qe"].std())
print("QE SD (1000 seeds, decaying):", m_decay["qe"].std())
print("Purity mean (1000 seeds, constant):", m_const["purity"].mean())
print("Purity mean (1000 seeds, decaying):", m_decay["purity"].mean())