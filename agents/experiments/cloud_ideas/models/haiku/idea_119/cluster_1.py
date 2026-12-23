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
    # mutual k-nearest-neighbour smoothing of the spectral rows
    Un = unit_rows(U)
    E = np.sqrt(((Un[:, None] - Un[None]) ** 2).sum(2))
    np.fill_diagonal(E, np.inf)
    k = 7
    nn = np.argsort(E, axis=1)[:, :k]
    knn = np.zeros((len(Un), len(Un)), dtype=bool)
    knn[np.arange(len(Un))[:, None], nn] = True
    mutual = knn & knn.T
    M = mutual.astype(float) + np.eye(len(Un))
    Us = unit_rows((M @ Un) / M.sum(1, keepdims=True))
    lab, centres = kmeans(Us, groups, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
