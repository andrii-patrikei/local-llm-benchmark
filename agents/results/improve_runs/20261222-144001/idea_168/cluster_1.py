import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps = 20
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    D = ((V[:, None] - centres[None]) ** 2).sum(2)
    order = np.argsort(D, axis=1)
    nearest = order[:, 0].copy()
    # soft boundary: blend boundary rows 10% toward the second centroid, shift decides
    d1, d2 = D[np.arange(len(V)), order[:, 0]], D[np.arange(len(V)), order[:, 1]]
    for i in np.where(d1 < 0.85 * d2)[0]:
        p = 0.9 * V[i] + 0.1 * centres[order[i, 1]]
        nearest[i] = int(np.argmin(((p - centres) ** 2).sum(1)))
    return lab, nearest