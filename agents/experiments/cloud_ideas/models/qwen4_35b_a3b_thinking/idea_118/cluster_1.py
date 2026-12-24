import numpy as np
from movement_lab import GROUPS, dist, links, top_vectors, train_map, unit_rows, kmeans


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
    w, Uraw, d = top_vectors(S, GROUPS)
    U = unit_rows(Uraw)
    n = len(U)
    M = np.zeros((n, n))
    runs = []
    for r in range(30):
        lab_r, C_r = kmeans(U, GROUPS, 1000 * seed + r, starts=1, rounds=100)
        runs.append((lab_r, C_r))
        M += (lab_r[:, None] == lab_r[None])
    M /= 30.0
    scores = np.array([M[np.arange(n), lab].sum() for lab, _ in runs])
    lab, C = runs[int(scores.argmax())]
    centres = np.stack([U[lab == j].mean(0) if (lab == j).any() else C[j]
                        for j in range(GROUPS)])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ Uraw / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)