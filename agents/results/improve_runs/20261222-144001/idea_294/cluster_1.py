import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    n, m = len(Ztr), len(Zte)
    maps, k = 20, int(0.8 * n)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    N = np.zeros((n, n))
    for i in range(maps):
        rng = np.random.default_rng(1000 * seed + i)
        sub = np.sort(rng.choice(n, size=k, replace=False))
        W = train_map(Ztr[sub], 1000 * seed + i, 7, passes=200)
        a = dist(Ztr[sub], W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr[sub], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S[np.ix_(sub, sub)] += Q[np.ix_(a, a)]
        T[:, sub] += Q[np.ix_(b, a)]
        N[np.ix_(sub, sub)] += 1
    S /= np.maximum(N, 1)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)