import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    ntr, nte = len(Ztr), len(Zte)
    S = np.zeros((ntr, ntr))
    T = np.zeros((nte, ntr))
    s = np.sqrt(np.mean(Ztr.var(0, ddof=1)))
    ncloud = 0
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        rng = np.random.default_rng(1000 * seed + i)
        for _ in range(4):
            Wm = W + 0.10 * s * rng.standard_normal(W.shape)
            a_m = dist(Ztr, Wm).argmin(1)
            b_m = dist(Zte, Wm).argmin(1)
            C_m = links(Ztr, Wm) + np.diag(2.0 * np.bincount(a_m, minlength=len(Wm)))
            d = np.sqrt(np.maximum(C_m.sum(1), 1e-12))
            Q_m = C_m / d[:, None] / d
            S += Q_m[np.ix_(a_m, a_m)]
            T += Q_m[np.ix_(b_m, a_m)]
            ncloud += 1
    S /= ncloud
    T /= ncloud
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)