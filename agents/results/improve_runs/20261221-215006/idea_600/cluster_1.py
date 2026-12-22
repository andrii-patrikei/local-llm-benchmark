import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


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


def cluster(Ztr, Zte, seed, beta=0.3, k=10):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Qtr), len(Qte)
    maps, size, passes = 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Qtr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Qtr, W).argmin(1), dist(Qte, W).argmin(1)
        C = links(Qtr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # mutual top-k nearest neighbours on the quantile-normalized features
    D = dist(Qtr, Qtr)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1)[:, :k]
    mutual = np.zeros((n, n))
    mutual[np.arange(n)[:, None], nn] = 1.0
    mutual = mutual * mutual.T          # keep only pairs where both are neighbours
    F = S * (1.0 + beta * mutual)
    w, U, dd = top_vectors(F, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte