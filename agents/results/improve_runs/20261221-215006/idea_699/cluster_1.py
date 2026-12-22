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


def _local_assign(Ztr, Zte, gtr, k=10):
    """Place each test row by the median of its k nearest training rows per group."""
    gtr = np.asarray(gtr)
    labels = np.unique(gtr)
    idx_by_g = [np.where(gtr == g)[0] for g in labels]
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    gte = np.empty(Zte.shape[0], dtype=int)
    for j in range(Zte.shape[0]):
        best_g, best_d = None, None
        for g, idx in zip(labels, idx_by_g):
            d = D[j, idx]
            m = min(k, idx.size)
            nearest = idx[np.argpartition(d, m - 1)[:m]]
            med = np.median(Ztr[nearest], axis=0)
            dd = np.abs(Zte[j] - med).sum()
            if best_d is None or dd < best_d:
                best_d, best_g = dd, g
        gte[j] = best_g
    return gte


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return gtr, _local_assign(Ztr, Zte, gtr, k=10)