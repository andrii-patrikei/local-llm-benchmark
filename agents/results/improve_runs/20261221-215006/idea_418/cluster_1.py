import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def rank_norm(A):
    """Replace each entry by its average rank in its row / (n-1): uniform [0,1] per row."""
    m, n = A.shape
    order = np.argsort(A, axis=1, kind='stable')
    sa = np.take_along_axis(A, order, axis=1)
    new = sa[:, 1:] != sa[:, :-1]
    gid = np.concatenate([np.zeros((m, 1), dtype=int), np.cumsum(new, axis=1)], axis=1)
    rows = np.repeat(np.arange(m), n)
    gmax = int(gid.max())
    pos = np.tile(np.arange(n), m)
    sums = np.zeros((m, gmax + 1)); np.add.at(sums, (rows, gid.ravel()), pos)
    cnts = np.zeros((m, gmax + 1)); np.add.at(cnts, (rows, gid.ravel()), 1)
    ranks_sorted = (sums / np.maximum(cnts, 1))[np.arange(m)[:, None], gid]
    ranks = np.empty((m, n)); np.put_along_axis(ranks, order, ranks_sorted, 1)
    return ranks / (n - 1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    S, T = rank_norm(S), rank_norm(T)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)