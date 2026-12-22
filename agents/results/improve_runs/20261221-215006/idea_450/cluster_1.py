import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows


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
    C2 = 0.5 * S + 0.5 * (S @ S)
    C2 = C2 / np.maximum(C2.sum(1, keepdims=True), 1e-12)
    w, U, d = top_vectors(C2, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    Tn = T / np.maximum(T.sum(1, keepdims=True), 1e-12)
    V = unit_rows(Tn @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)