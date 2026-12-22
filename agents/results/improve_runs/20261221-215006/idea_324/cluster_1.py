import numpy as np
from movement_lab import (train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    rng = np.random.default_rng(seed)
    n = len(Ztr)
    S = np.zeros((n, n)); N = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for i in range(30):
        idx = rng.choice(n, 350, replace=False)
        Zs = Ztr[idx]
        W = train_map(Zs, 1000 * seed + i, 8, passes=100)
        a = dist(Zs, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S[np.ix_(idx, idx)] += Q[np.ix_(a, a)]
        N[np.ix_(idx, idx)] += 1
        T[:, idx] += Q[np.ix_(b, a)]
    S /= np.maximum(N, 1)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
