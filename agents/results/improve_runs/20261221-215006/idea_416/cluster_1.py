import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, p = Ztr.shape
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    maps, size, passes = 30, 8, 100
    rng = np.random.RandomState(1000003 + seed)
    for i in range(maps):
        cols = np.sort(rng.choice(p, 18, replace=False))
        Zs, Zt = Ztr[:, cols], Zte[:, cols]
        W = train_map(Zs, 1000 * seed + i, size, passes=passes)
        a, b = dist(Zs, W).argmin(1), dist(Zt, W).argmin(1)
        C = links(Zs, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)