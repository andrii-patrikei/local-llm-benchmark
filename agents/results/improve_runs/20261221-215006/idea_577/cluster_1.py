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


def _knn_fix(Qtr, Qte, gtr, gte, k=3):
    """Replace a test row's group by the unique majority group of its k nearest
    training rows (Manhattan distance on the quantile-normalized features)."""
    from movement_lab import dist
    D = dist(Qtr, Qte, manhattan=True)
    idx = np.argpartition(D, min(k, D.shape[0]) - 1, axis=0)[:k]
    lab = gtr[idx]                                        # (k, Nte)
    C = (lab[:, :, None] == np.arange(7)[None, None, :]).sum(0)   # (Nte, 7) counts
    s = np.sort(C, axis=1)
    maj = C.argmax(1)
    change = (maj != gte) & (s[:, -1] > s[:, -2])          # unique majority only
    return np.where(change, maj, gte)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    return gtr, _knn_fix(Ztr, Zte, gtr, gte, 3)