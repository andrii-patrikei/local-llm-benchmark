import numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows, GROUPS


def bounded_dist(A, B):
    return np.minimum(np.abs(A[:, None, :] - B[None]), 2.0).sum(2)


def bounded_links(Z, W):
    two = np.argsort(bounded_dist(Z, W), axis=1)[:, :2]
    C = np.zeros((len(W), len(W)))
    np.add.at(C, (two[:, 0], two[:, 1]), 1)
    return C + C.T


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr = np.ascontiguousarray(np.clip(Ztr, -3, 3))
    Zte = np.ascontiguousarray(np.clip(Zte, -3, 3))
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = bounded_dist(Ztr, W).argmin(1)
        b = bounded_dist(Zte, W).argmin(1)
        C = bounded_links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)