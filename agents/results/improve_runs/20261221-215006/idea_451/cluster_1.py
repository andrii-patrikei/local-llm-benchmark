import numpy as np
from statistics import NormalDist
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


def _rank_transform(Z):
    """Per-column empirical CDF -> normal quantiles (average ranks for ties)."""
    n = len(Z)
    Zt = np.empty_like(Z)
    nd = NormalDist()
    for j in range(Z.shape[1]):
        x = Z[:, j]
        uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
        start = np.concatenate([[0.0], np.cumsum(counts)[:-1]])
        r = start[inv] + (counts + 1)[inv] / 2.0      # 1-based average ranks
        p = (r - 0.5) / n
        Zt[:, j] = np.array([nd.inv_cdf(v) for v in p])
    return Zt


def cluster(Ztr, Zte, seed):
    Zte = np.clip(Zte, -3, 3)
    Ztr = _rank_transform(Ztr)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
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