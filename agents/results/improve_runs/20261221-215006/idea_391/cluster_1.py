import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    Ws = [train_map(Ztr, 1000 * seed + i, size, passes=passes) for i in range(maps)]
    # weight of each map: 1 / (1 + mean nearest-prototype Manhattan distance of the
    # test rows); maps with prototypes close to the test rows count more
    w = np.array([1.0 / (1.0 + dist(Zte, W).min(1).mean()) for W in Ws])
    w /= w.sum()
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i, W in enumerate(Ws):
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += w[i] * Q[np.ix_(a, a)]
        T += w[i] * Q[np.ix_(b, a)]
    _, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / _)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)