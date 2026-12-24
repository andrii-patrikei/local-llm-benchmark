import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        order = np.argsort(dist(Ztr, W), axis=1)
        a = order[:, 0]
        tb = dist(Zte, W).argmin(1)
        m = len(W)
        C = np.zeros((m, m))
        for p in range(4):
            for q in range(p + 1, 4):
                u, v = order[:, p], order[:, q]
                w = 2.0 / q
                np.add.at(C, (u, v), w)
                np.add.at(C, (v, u), w)
        C += np.diag(2.0 * np.bincount(a, minlength=m))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(tb, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)