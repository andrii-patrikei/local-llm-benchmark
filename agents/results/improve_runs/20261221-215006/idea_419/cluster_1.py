import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    """vote_links ensemble, but each map trains on a deterministic 85% subsample
    (seed + m); winners and links are still computed from all training rows."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for m in range(maps):
        rng = np.random.default_rng(seed + m)
        idx = rng.choice(n, size=int(round(0.85 * n)), replace=False)
        W = train_map(Ztr[idx], 1000 * seed + m, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)