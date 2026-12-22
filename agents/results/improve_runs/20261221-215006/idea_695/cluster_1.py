import math
import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, GROUPS


def _quantile_table(N):
    tab = np.empty(N)
    s2 = math.sqrt(2.0)
    for r in range(N):
        p = (r + 0.5) / N
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * (1.0 + math.erf(mid / s2)) < p:
                lo = mid
            else:
                hi = mid
        tab[r] = 0.5 * (lo + hi)
    return tab


def _qnorm(Ztr, Zte, clip):
    N, d = Ztr.shape
    tab = _quantile_table(N)
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, p=2.0):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    C = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        used = np.unique(a)
        U = top_vectors(links(Ztr, W)[np.ix_(used, used)] + 1e-9, GROUPS)[1]
        node_lab = np.zeros(len(W), int)
        node_lab[used] = kmeans(unit_rows(U), GROUPS, seed)[0]
        empty = np.setdiff1d(np.arange(len(W)), used)
        if len(empty):
            node_lab[empty] = node_lab[used[dist(W[empty], W[used]).argmin(1)]]
        lab_tr = node_lab[a]
        lab_te = node_lab[dist(Zte, W).argmin(1)]
        C += (lab_tr[:, None] == lab_tr[None, :])
        T += (lab_te[:, None] == lab_tr[None, :])
    C = C.astype(float) ** p
    S = 0.5 * (C + C.T)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Tn = T.astype(float) ** p
    dt = np.sqrt(np.maximum(Tn.sum(1), 1e-12))
    V = unit_rows(Tn / dt[:, None] / d[None, :] @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)