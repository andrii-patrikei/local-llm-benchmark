import math
import numpy as np
from movement_lab import vote_links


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


def cluster(Ztr, Zte, seed):
    P = np.vstack([Ztr, Zte])
    N, d = P.shape
    tab = _quantile_table(N)
    Q = np.empty_like(P, dtype=float)
    for j in range(d):
        col = P[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Q[:, j] = tab[ranks]
    Q = np.clip(Q, -2.5, 2.5)
    return vote_links(Q[:len(Ztr)], Q[len(Ztr):], seed, maps=30, size=8, passes=100)