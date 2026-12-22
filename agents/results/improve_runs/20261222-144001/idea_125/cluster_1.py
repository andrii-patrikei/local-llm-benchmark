import numpy as np
from movement_lab import (train_map, dist, links, top_vectors,
                          unit_rows, kmeans)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes, k = 20, 7, 200, 6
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
    w, U, d = top_vectors(S, k)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    lab_te = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    costs = []
    for g in range(k):
        Zg = Ztr[lab == g]
        costs.append(np.inf if len(Zg) < 2 else ((Zg - Zg.mean(0)) ** 2).sum(1).mean())
    g = int(np.argmin(costs))
    lab2, lab2_te = lab.copy(), lab_te.copy()
    sub = np.where(lab == g)[0]
    if len(sub) >= 2:
        sub_lab, sub_C = kmeans(Uu[sub], 2, seed)
        lab2[sub[sub_lab == 0]] = k
        te_g = np.where(lab_te == g)[0]
        if len(te_g):
            lab2_te[te_g] = g + ((V[te_g, None] - sub_C[None]) ** 2).sum(2).argmin(1)
    return lab2, lab2_te