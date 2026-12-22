import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps = 30
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)

    gs = np.arange(GROUPS)
    gtr = lab.copy()
    diag = np.diagonal(S)
    for _ in range(3):
        M = (gtr[:, None] == gs[None, :]).astype(float)
        A = (S @ M - diag[:, None] * M) / np.maximum(M.sum(0)[None, :] - M, 1.0)
        gtr = A.argmax(1)
        Mt = (gtr[:, None] == gs[None, :]).astype(float)
        gte = (T @ Mt / np.maximum(Mt.sum(0)[None, :], 1.0)).argmax(1)
    return gtr, gte