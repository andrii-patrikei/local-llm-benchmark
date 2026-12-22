import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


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
    w, U, d = top_vectors(S, GROUPS)
    Uu = unit_rows(U)
    _, _, Vt = np.linalg.svd(Uu, full_matrices=False)
    v = Vt[0]
    if v @ Uu.mean(0) < 0:
        v = -v
    dd = 1.0 - Uu @ v
    n_trim = int(round(0.05 * len(Uu)))
    keep = np.argsort(dd)[:len(Uu) - n_trim]
    lab, centres = kmeans(Uu[keep], GROUPS, seed)
    lab_all = np.empty(len(Uu), int)
    lab_all[keep] = lab
    rest = np.setdiff1d(np.arange(len(Uu)), keep)
    if len(rest):
        lab_all[rest] = ((Uu[rest][:, None] - centres[None]) ** 2).sum(2).argmin(1)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab_all, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)