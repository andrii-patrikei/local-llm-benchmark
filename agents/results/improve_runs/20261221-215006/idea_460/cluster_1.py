import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans

GROUPS = 7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        L = (a[:, None] == a[None, :]).astype(float)
        rs = L.sum(1)
        S += L / (rs[:, None] + rs[None, :] - L) / maps
        Lt = (b[:, None] == a[None, :]).astype(float)
        rts, rrs = Lt.sum(1), Lt.sum(0)
        den = np.maximum(rts[:, None] + rrs[None, :] - Lt, 1e-12)
        T += Lt / den / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
