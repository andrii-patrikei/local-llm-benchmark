import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    n, m = len(Ztr), len(Zte)
    S, T = np.zeros((n, n)), np.zeros((m, n))
    S0, T0 = np.zeros((n, n)), np.zeros((m, n))
    used = 0
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        frac = float(np.mean(np.bincount(a, minlength=len(W)) >= 1))
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S0 += Q[np.ix_(a, a)]
        T0 += Q[np.ix_(b, a)]
        if frac >= 0.60:
            S += Q[np.ix_(a, a)]
            T += Q[np.ix_(b, a)]
            used += 1
    if used == 0:
        S, T, used = S0, T0, 30
    S /= used
    T /= used
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)