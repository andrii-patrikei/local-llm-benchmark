import numpy as np
from movement_lab import kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

    def unit(X):
        return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)

    Ua = unit(A)
    C = np.clip(Ua @ Ua.T, 0, 1)          # cosine similarity matrix, clipped to [0,1]
    T = np.clip(unit(B) @ Ua.T, 0, 1)     # test rows against training rows
    d = np.sqrt(np.maximum(C.sum(1), 1e-12))
    M = C / d[:, None] / d                # symmetric normalization D^-0.5 C D^-0.5
    w, U = np.linalg.eigh(M)
    U, w = U[:, -GROUPS:], w[-GROUPS:]
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    lab, centres = kmeans(U, GROUPS, seed)
    td = np.sqrt(np.maximum(T.sum(1), 1e-12))
    V = T / td[:, None] / d @ U / w       # out-of-sample embedding of the test rows
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)