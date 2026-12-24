import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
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
    w, U, d = top_vectors(S, 7)
    unit = unit_rows(U)
    lab, _ = kmeans(unit, 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    E = ((V[:, None] - unit[None]) ** 2).sum(2)
    idx = np.argpartition(E, 9, axis=1)[:, :9]
    out = np.zeros(len(Zte), int)
    for r in range(len(Zte)):
        sel = idx[r]
        wt = 1.0 / (np.sqrt(E[r, sel]) + 1e-6)
        out[r] = np.bincount(lab[sel], weights=wt, minlength=7).argmax()
    return lab, out