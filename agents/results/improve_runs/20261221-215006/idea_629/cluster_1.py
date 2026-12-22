import math
import numpy as np
from movement_lab import top_vectors, unit_rows, kmeans, dist, GROUPS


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
    # Gaussian kernel on the full pairwise Manhattan distances of the
    # quantile-normalized training features (map-independent, so the mean
    # over the 30 maps collapses to this single kernel).
    D = dist(Ztr, Ztr)
    sigma = np.median(D)
    K = np.exp(-0.5 * (D / sigma) ** 2)
    d = np.sqrt(np.maximum(K.sum(1), 1e-12))
    Q = K / d[:, None] / d
    w, U, dd = top_vectors(Q, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # Nyström-style extension of the test rows into the same space
    Dte = dist(Zte, Ztr)
    T = np.exp(-0.5 * (Dte / sigma) ** 2) / d[None, :]
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)