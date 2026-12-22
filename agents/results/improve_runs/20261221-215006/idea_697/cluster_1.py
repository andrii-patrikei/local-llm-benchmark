import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans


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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, M = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        S += C[np.ix_(a, a)]
        T += C[np.ix_(b, a)]
    d = np.maximum(S.sum(1), 1e-9)
    S /= np.sqrt(np.outer(d, d))
    np.fill_diagonal(S, 0.0)
    w, U, _ = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    t = np.maximum(T.sum(1), 1e-9)
    Tn = T / np.sqrt(np.outer(t, d))
    V = unit_rows((Tn @ U) / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)