import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def _unit(A):
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def cluster(Ztr, Zte, seed):
    A, B = _unit(np.clip(Ztr, -2, 2)), _unit(np.clip(Zte, -2, 2))
    S = np.zeros((len(A), len(A)))
    T = np.zeros((len(B), len(A)))
    for i in range(20):
        W = train_map(A, 1000 * seed + i, 7, passes=200)
        a = dist(A, W, False).argmin(1)      # Euclidean on unit rows == cosine winner
        b = dist(B, W, False).argmin(1)
        C = links(A, W, False) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)