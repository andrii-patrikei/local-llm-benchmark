import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps = 20
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 8)
    lab8, centres = kmeans(unit_rows(U), 8, seed)
    rT = np.sqrt(np.maximum(T.sum(1), 1e-12))
    V = unit_rows(((T / rT[:, None]) / d) @ U / w)
    lte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

    means = np.stack([Ztr[lab8 == j].mean(0) if (lab8 == j).any()
                      else np.zeros(Ztr.shape[1]) for j in range(8)])
    present = [(lab8 == j).any() for j in range(8)]
    bi, bj, bd = -1, -1, np.inf
    for i in range(8):
        if not present[i]:
            continue
        for j in range(i + 1, 8):
            if not present[j]:
                continue
            md = np.abs(means[i] - means[j]).sum()
            if md < bd:
                bd, bi, bj = md, i, j
    lab8[lab8 == bj] = bi
    lte[lte == bj] = bi
    uniq = np.unique(np.concatenate([lab8, lte]))
    remap = {u: k for k, u in enumerate(uniq)}
    return np.array([remap[x] for x in lab8]), np.array([remap[x] for x in lte])