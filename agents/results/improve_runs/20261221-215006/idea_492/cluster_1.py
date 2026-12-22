import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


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
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    # group centroids in the 7-dim eigenvector space: mean of the eigenvector rows of each group
    C = np.stack([Uu[lab == g].mean(0) if (lab == g).any() else centres[g] for g in range(GROUPS)])
    # test rows into the same space: unit Nyström projection through the map co-associations,
    # plus the mean of the unit eigenvector rows of the 5 nearest training rows
    Vn = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    idx = np.argsort(dist(Zte, Ztr, False), 1)[:, :5]
    Vk = unit_rows(Uu[idx].mean(1))
    V = unit_rows(unit_rows(Vn) + Vk)
    # nearest group centroid, Euclidean in the eigenvector space
    return lab, ((V[:, None] - C[None]) ** 2).sum(2).argmin(1)
