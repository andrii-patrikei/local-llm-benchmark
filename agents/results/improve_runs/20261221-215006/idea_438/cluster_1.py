import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -3, 3)
    Zte = np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, d = Ztr.shape
    S = np.zeros((n, n))
    rel = np.zeros(d)
    rng = np.random.default_rng(seed + 12345)
    sample = 60
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        idx = rng.choice(n, sample, replace=False)
        orig = a[idx]
        for c in range(d):
            partner = rng.integers(0, n, sample)
            Z2 = Ztr[idx].copy()
            Z2[:, c] = Ztr[partner, c]
            b = dist(Z2, W).argmin(1)
            rel[c] += (b != orig).mean() / maps
    w, U, _ = top_vectors(S, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    wt = rel / rel.sum()
    D = (np.abs(Zte[:, None, :] - Ztr[None]) * wt).sum(2)
    return lab, lab[D.argmin(1)]