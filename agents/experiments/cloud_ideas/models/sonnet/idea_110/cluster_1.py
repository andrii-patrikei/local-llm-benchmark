import numpy as np
from movement_lab import dist, train_map, links, top_vectors, unit_rows, kmeans

K, LAM = 7, 1.0


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps = 20
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    lab, C = kmeans(unit_rows(U), K, seed)
    X = unit_rows(U)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    target = len(X) / K
    pen = LAM * (np.bincount(lab, minlength=K) / target - 1)
    for _ in range(50):
        lab = (((X[:, None] - C[None]) ** 2).sum(2) + pen).argmin(1)
        C = np.stack([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(K)])
        pen = 0.5 * pen + 0.5 * LAM * (np.bincount(lab, minlength=K) / target - 1)
    return lab, (((V[:, None] - C[None]) ** 2).sum(2) + pen).argmin(1)
