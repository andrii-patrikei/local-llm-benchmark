import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows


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
    w, U, d = top_vectors(S, groups)
    Un = unit_rows(U)
    lab, centres = kmeans(Un, groups, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    # spread of each group: median distance of its training rows to its centre
    r = np.array([np.median(np.sqrt(((Un[lab == j] - centres[j]) ** 2).sum(1)))
                  if (lab == j).any() else 1.0 for j in range(groups)])
    r = np.maximum(r, 1e-9)
    D = np.sqrt(((V[:, None] - centres[None]) ** 2).sum(2))
    return lab, (D / r[None]).argmin(1)
