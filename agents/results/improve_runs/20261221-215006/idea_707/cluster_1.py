import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS
from best import _qnorm


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, passes, block = 30, 8, 100, 3
    Qs_tr, Qs_te = [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        Qs_tr.append(Q[np.ix_(a, a)])
        Qs_te.append(Q[np.ix_(b, a)])
    Qs_tr = np.stack(Qs_tr)
    Qs_te = np.stack(Qs_te)
    nb = maps // block
    parts_tr = np.stack([Qs_tr[j * block:(j + 1) * block].mean(0) for j in range(nb)])
    parts_te = np.stack([Qs_te[j * block:(j + 1) * block].mean(0) for j in range(nb)])
    S = np.median(parts_tr, 0)
    T = np.median(parts_te, 0)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)