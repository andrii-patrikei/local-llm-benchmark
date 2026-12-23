import numpy as np
from movement_lab import dist, train_map, links, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    m = Ztr.mean(0)
    e, V = np.linalg.eigh(np.cov(Ztr.T))
    M = (V * (np.maximum(e, 0) + 0.05 * e.mean()) ** -0.25) @ V.T
    A, B = (Ztr - m) @ M, (Zte - m) @ M
    c = np.sqrt(Ztr.var(0).sum() / A.var(0).sum())
    A, B = A * c, B * c
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    maps = 20
    for i in range(maps):
        X, Y = (Ztr, Zte) if i < 10 else (A, B)
        W = train_map(X, 1000 * seed + i, 7, passes=200)
        a, b = dist(X, W).argmin(1), dist(Y, W).argmin(1)
        C = links(X, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    R = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((R[:, None] - centres[None]) ** 2).sum(2).argmin(1)
