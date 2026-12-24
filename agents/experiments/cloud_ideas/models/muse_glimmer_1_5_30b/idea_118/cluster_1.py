import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS


def _vote_links_scaled(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        d = dist(Ztr, W)
        r = np.maximum(np.partition(d.T, 4, axis=1)[:, 4], 1e-9)
        d_adj = d / r[None, :]
        a = d_adj.argmin(1)
        two = np.argsort(d_adj, axis=1)[:, :2]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C = C + C.T
        b = (dist(Zte, W) / r[None, :]).argmin(1)
        C = C + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dnorm = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dnorm[:, None] / dnorm
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return _vote_links_scaled(Ztr, Zte, seed, maps=20, size=7, passes=200)
