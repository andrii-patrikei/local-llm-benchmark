import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for c in (2.0, 3.0, 4.0):
        Zc, Zt = np.clip(Ztr, -c, c), np.clip(Zte, -c, c)
        for i in range(10):
            W = train_map(Zc, 1000 * seed + i, 8, passes=100)
            a, b = dist(Zc, W).argmin(1), dist(Zt, W).argmin(1)
            C = links(Zc, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 30
            T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)