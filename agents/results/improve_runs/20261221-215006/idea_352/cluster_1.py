import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    pos = np.arange(n) % 8
    for i in range(maps):
        drop = {(2 * i) % 8, (2 * i + 1) % 8}
        keep = np.array([p not in drop for p in pos])
        kidx = np.where(keep)[0]
        W = train_map(Ztr[kidx], 1000 * seed + i, size, passes=passes)
        a = dist(Ztr[kidx], W).argmin(1)
        C = links(Ztr[kidx], W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        b = dist(Zte, W).argmin(1)
        S[np.ix_(kidx, kidx)] += Q[np.ix_(a, a)] / maps
        T[:, kidx] += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)