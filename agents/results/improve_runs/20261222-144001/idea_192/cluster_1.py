import numpy as np
from movement_lab import (train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS)


def cluster(Ztr, Zte, seed):
    """vote_links, but each entry of the averaged vote matrix is weighted by how
    consistently the 20 maps agree on it: S *= 1 + alpha * (1 - V/max V), V the
    variance across maps of that entry."""
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, alpha = 20, 0.5
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    Qs = np.empty((maps, len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Qs[i] = Q[np.ix_(a, a)]
        S += Qs[i]
        T += Q[np.ix_(b, a)]
    S /= maps
    T /= maps
    V = Qs.var(0)
    mx = V.max()
    if mx > 0:
        S *= 1.0 + alpha * (1.0 - V / mx)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Vt = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((Vt[:, None] - centres[None]) ** 2).sum(2).argmin(1)