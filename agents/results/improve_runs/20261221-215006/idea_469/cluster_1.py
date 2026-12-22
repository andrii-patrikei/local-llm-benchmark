import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        # rank-normalize each map's co-association matrix (average ranks per row)
        R = np.empty_like(C, dtype=float)
        for r in range(C.shape[0]):
            vals, inv, cnts = np.unique(C[r], return_inverse=True, return_counts=True)
            st = np.concatenate([[0.0], np.cumsum(cnts)[:-1]])
            R[r] = (st + (cnts - 1) / 2.0)[inv]
        R /= C.shape[1] - 1
        d = np.sqrt(np.maximum(R.sum(1), 1e-12))
        Q = R / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, dv = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dv @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)