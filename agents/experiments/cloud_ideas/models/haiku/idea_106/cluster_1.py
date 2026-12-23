import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans


def links_strong(Z, W, manhattan=True):
    """Like links, but a row adds a link between its best and second-best node only when the
    second-best distance is at most 1.5 times the best distance."""
    D = dist(Z, W, manhattan)
    two = np.argsort(D, axis=1)[:, :2]
    d1 = D[np.arange(len(Z)), two[:, 0]]
    d2 = D[np.arange(len(Z)), two[:, 1]]
    keep = d2 <= 1.5 * d1
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[keep, 0], two[keep, 1]), 1)
    return C + C.T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links_strong(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
