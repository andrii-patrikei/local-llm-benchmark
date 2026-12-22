import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        D = dist(Ztr, W)
        a, b = D.argmin(1), dist(Zte, W).argmin(1)
        cnt = np.bincount(a, minlength=len(W))
        spread = np.full(len(W), np.nan)
        for n in range(len(W)):
            if cnt[n]:
                spread[n] = D[a == n, n].mean()
        used = np.where(~np.isnan(spread))[0]
        med = np.median(spread[used])
        boost = np.full(len(W), 2.0)
        for n in used:
            if spread[n] > 1.5 * med:
                boost[n] = 2.0 * med / spread[n]
        C = links(Ztr, W) + np.diag(boost * cnt)
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)