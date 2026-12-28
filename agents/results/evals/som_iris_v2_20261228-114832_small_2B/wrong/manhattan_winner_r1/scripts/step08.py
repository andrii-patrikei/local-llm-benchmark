from som_lab import load_iris, train_som, evaluate
import numpy as np

def manhattan_distances(Xz, W):
    return ((Xz[:, None, :] - W[None, :, :]) ** 2).sum(axis=2)

X, Xz, y = load_iris()
W, _ = train_som(Xz, seed=42)

# Evaluate with Euclidean distance
W_euclidean = W.copy()
m_euclidean = evaluate(Xz, W_euclidean, y, 8, 5)
print("Euclidean purity:", m_euclidean["purity"])

# Evaluate with Manhattan distance
W_mah = W.copy()
m_mah = evaluate(Xz, W_mah, y, 8, 5)
print("Manhattan purity:", m_mah["purity"])

print("Purity difference:", m_mah["purity"] - m_euclidean["purity"])