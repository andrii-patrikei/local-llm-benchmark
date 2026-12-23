import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    n = len(Ztr)
    D = dist(Ztr, Ztr)
    r = np.sort(D, axis=1)[:, 10]          # column 0 is the row itself
    p = r / r.sum()
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        rng = np.random.default_rng(1000 * seed + i)
        Zr = Ztr[rng.choice(n, size=n, replace=True, p=p)]
        W = train_map(Zr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
