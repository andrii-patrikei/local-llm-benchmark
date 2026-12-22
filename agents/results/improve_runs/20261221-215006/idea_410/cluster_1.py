import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, m = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dn = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dn[:, None] / dn
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    X = unit_rows(U)
    k = GROUPS
    # balanced init: sort rows by first eigenvector, contiguous equal-size chunks
    order = np.argsort(X[:, 0], kind='stable')
    base = n // k
    lab = np.empty(n, dtype=int)
    lab[order[:base * k]] = np.repeat(np.arange(k), base)
    lab[order[base * k:]] = k - 1
    cent = None
    for it in range(20):
        cent = np.stack([X[lab == g].mean(0) if np.any(lab == g)
                         else X[order[g * base]] for g in range(k)])
        new = ((X[:, None] - cent[None]) ** 2).sum(2).argmin(1)
        if np.array_equal(new, lab):
            break
        lab = new
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    return lab, gte