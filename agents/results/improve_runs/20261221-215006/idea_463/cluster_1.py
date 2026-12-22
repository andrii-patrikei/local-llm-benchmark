import numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows, dist, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        k = len(W)
        A = dist(Ztr, W).argsort(1)[:, :2]
        B = dist(Zte, W).argsort(1)[:, :2]
        a1, a2 = A[:, 0], A[:, 1]
        b1, b2 = B[:, 0], B[:, 1]
        pa = np.minimum(a1, a2).astype(np.int64) * k + np.maximum(a1, a2)
        pb = np.minimum(b1, b2).astype(np.int64) * k + np.maximum(b1, b2)
        S += (a1[:, None] == a1[None, :]) | (pa[:, None] == pa[None, :])
        T += (a1[None, :] == b1[:, None]) | (pa[None, :] == pb[:, None])
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)