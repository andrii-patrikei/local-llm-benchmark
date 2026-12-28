from som_lab import load_iris, train_many, evaluate_many

X, Xz, y = load_iris()

# Test with 200 seeds
m_const_200 = evaluate_many(Xz, train_many(Xz, seeds=range(200), alpha=(0.05, 0.05), sigma=(3.0, 0.5)), y, 8, 5)
m_decay_200 = evaluate_many(Xz, train_many(Xz, seeds=range(200), alpha=(0.5, 0.01), sigma=(3.0, 0.5)), y, 8, 5)

print("200 seeds - QE mean (const):", m_const_200["qe"].mean())
print("200 seeds - QE mean (decay):", m_decay_200["qe"].mean())
print("200 seeds - QE diff:", m_const_200["qe"].mean() - m_decay_200["qe"].mean())
print("200 seeds - QE SD const:", m_const_200["qe"].std())
print("200 seeds - QE SD decay:", m_decay_200["qe"].std())