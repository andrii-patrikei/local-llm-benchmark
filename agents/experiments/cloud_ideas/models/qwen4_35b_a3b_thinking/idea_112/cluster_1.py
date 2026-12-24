import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans

GROUPS = 7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, 10)
    unit = unit_rows(U)
    lab10, _ = kmeans(unit, 10, seed)
    lab = lab10.copy()
    while len(np.unique(lab)) > GROUPS:
        M = np.full((10, 10), -np.inf)
        for i in range(10):
            for j in range(i + 1, 10):
                ri, rj = lab == i, lab == j
                if ri.any() and rj.any():
                    M[i, j] = M[j, i] = S[np.ix_(ri, rj)].mean()
        if not np.isfinite(M).any():
            break
        i, j = np.unravel_index(np.argmax(np.triu(M, 1)), M.shape)
        lab[lab == j] = i
    uniq = np.unique(lab)
    remap = {u: k for k, u in enumerate(uniq)}
    lab = np.array([remap[u] for u in lab])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    centres = np.stack([unit[lab == g].mean(0) for g in range(len(uniq))])
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte