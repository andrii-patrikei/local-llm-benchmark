import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    # size weighting: each centre scaled by sqrt(group_size / median_group_size)
    sizes = np.bincount(lab, minlength=GROUPS)
    med = np.median(sizes[sizes > 0])
    wt = np.sqrt(sizes / med)
    C = centres * wt[:, None]
    gte = ((V[:, None] - C[None]) ** 2).sum(2).argmin(1)
    return lab, gte