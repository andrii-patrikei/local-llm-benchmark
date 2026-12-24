import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans


def vote_links8(Ztr, Zte, seed, maps=20, size=7, passes=200):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 8)
    lab8, _ = kmeans(unit_rows(U), 8, seed)
    best = (-np.inf, 0, 1)
    for i in range(8):
        for j in range(i + 1, 8):
            m = S[np.ix_(lab8 == i, lab8 == j)].mean() if (lab8 == i).any() and (lab8 == j).any() else -np.inf
            if m > best[0]:
                best = (m, i, j)
    _, i, j = best
    lab = np.where(lab8 == j, i, lab8)
    uniq = np.unique(lab)
    remap = {v: k for k, v in enumerate(uniq)}
    lab = np.array([remap[v] for v in lab])
    Uu = unit_rows(U)
    centres = np.stack([Uu[lab == k].mean(0) for k in range(len(uniq))])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links8(Ztr, Zte, seed, maps=20, size=7, passes=200)
