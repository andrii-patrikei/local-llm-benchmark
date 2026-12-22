import numpy as np
from movement_lab import train_map, links, dist, kmeans, top_vectors, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    gtr = lab
    k = 20
    gte = np.zeros(len(Zte), int)
    for t in range(len(Zte)):
        idx = np.argsort(T[t])[::-1][:k]
        wt = T[t][idx]
        wt = wt / wt.sum() if wt.sum() > 0 else np.full(k, 1.0 / k)
        sc = np.zeros(GROUPS)
        np.add.at(sc, gtr[idx], wt)
        gte[t] = int(sc.argmax())
    return gtr, gte