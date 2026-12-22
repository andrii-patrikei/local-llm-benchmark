import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """vote_links (30 short robust maps, 8x8, 100 passes) but the spectral reading
    is sharpened: each of the 7 eigenvector columns is scaled by its F-ratio
    (between/within group variance under a k=7 k-means partition) before k-means
    re-runs on the scaled columns."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    F = np.zeros(GROUPS)
    n = len(Uu)
    for j in range(GROUPS):
        col = Uu[:, j]
        gm = col.mean()
        between = 0.0
        within = 0.0
        for g in range(GROUPS):
            m = lab == g
            if m.any():
                between += (col[m].mean() - gm) ** 2 * m.sum()
                within += ((col[m] - col[m].mean()) ** 2).sum()
        F[j] = (between / n) / max(within / n, 1e-12)
    lab, centres = kmeans(Uu * F, GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w) * F
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)