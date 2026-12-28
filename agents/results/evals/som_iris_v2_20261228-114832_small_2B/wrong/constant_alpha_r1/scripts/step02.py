from som_lab import load_iris, train_som, train_many, evaluate, evaluate_many, distances, quantisation_error, topographic_error, purity

X, Xz, y = load_iris()
W_const, _ = train_som(Xz, seed=42, alpha=(0.05, 0.05), sigma=(3.0, 0.5))
m_const = evaluate(Xz, W_const, y, 8, 5)
print("Constant alpha (0.05, 0.05):", m_const)

W_decay, _ = train_som(Xz, seed=42, alpha=(0.5, 0.01), sigma=(3.0, 0.5))
m_decay = evaluate(Xz, W_decay, y, 8, 5)
print("Decaying alpha (0.5, 0.01):", m_decay)

print("QE diff:", m_const["qe"] - m_decay["qe"])
print("QE mean (200 seeds):", evaluate_many(Xz, train_many(Xz, seeds=range(200)), y, 8, 5)["qe"].mean())