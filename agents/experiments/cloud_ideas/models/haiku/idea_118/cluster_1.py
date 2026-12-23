import numpy as np
from movement_lab import vote_links, train_map, lattice, dist, links, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes, groups = 20, 7, 200, 7
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # raw feature closeness, Manhattan, scaled by the median off-diagonal distance
    D = dist(Ztr, Ztr)
    off = D[~np.eye(len(D), dtype=bool)]
    h = float(np.median(off))
    K = np.exp(-D / h)
    S = (1 - 0.2) * S + 0.2 * K
    w, U, d = top_vectors(S, groups)
    lab, centres = kmeans(unit_rows(U), groups, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
