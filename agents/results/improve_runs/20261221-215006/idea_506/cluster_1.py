import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    """Consensus co-association from bagged robust maps.

    30 robust 8x8 maps; each map is trained on a bootstrap resample of the
    training rows (rows drawn with replacement, n draws). The co-association
    matrix S accumulates, per map, the normalized link similarity Q between
    sample rows, only for pairs where both rows exist in that map's sample
    (absent rows simply get no contribution). T holds test-row similarities
    to the rows present in each sample. Spectral embedding of S, k-means for
    the training groups, and the standard C-based projection for test rows.
    """
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    rng = np.random.default_rng(seed * 1000 + 17)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    maps, size, passes = 30, 8, 100
    for i in range(maps):
        b = rng.integers(0, n, n)                      # bootstrap over rows
        W = train_map(Ztr[b], 1000 * seed + i, size, passes=passes)
        a = dist(Ztr[b], W).argmin(1)
        bt = dist(Zte, W).argmin(1)
        C = links(Ztr[b], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        II, JJ = np.broadcast_arrays(b[:, None], b[None, :])
        np.add.at(S, (II, JJ), Q[np.ix_(a, a)])       # only pairs present in this sample
        TI, TJ = np.broadcast_arrays(np.arange(m)[:, None], b[None, :])
        np.add.at(T, (TI, TJ), Q[np.ix_(bt, a)])
    S /= maps
    T /= maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)