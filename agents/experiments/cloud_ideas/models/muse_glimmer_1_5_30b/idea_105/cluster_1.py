import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, GROUPS


def gated_links(Z, W):
    D = dist(Z, W)
    order = np.argsort(D, axis=1)
    vals = np.take_along_axis(D, order, axis=1)
    keep = (vals[:, 1] - vals[:, 0]) / np.maximum(vals[:, 1], 1e-12) > 0.05
    two = order[keep, :2]
    C = np.zeros((len(W), len(W)))
    if len(two):
        np.add.at(C, (two[:, 0], two[:, 1]), 1.0)
    return C + C.T


def gated_vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = gated_links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return gated_vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
