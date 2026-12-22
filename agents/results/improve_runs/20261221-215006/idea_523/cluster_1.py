import math
import numpy as np
from movement_lab import vote_links, kmeans


def _qtab(N):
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
    tab = _qtab(N)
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


def _child_rank(Z, k=54, seed=0):
    """Rank-normalize each feature inside groups of rows inferred to be one child."""
    lab, _ = kmeans(np.clip(Z, -3.0, 3.0), k, seed, starts=5, rounds=50)
    out = np.empty_like(Z)
    for c in np.unique(lab):
        idx = np.where(lab == c)[0]
        tab = _qtab(len(idx))
        for j in range(Z.shape[1]):
            col = Z[idx, j]
            order = np.argsort(col, kind="stable")
            r = np.empty(len(idx), dtype=np.int64)
            r[order] = np.arange(len(idx))
            out[idx, j] = tab[r]
    return out


def cluster(Ztr, Zte, seed):
    Ztr = _child_rank(np.clip(Ztr, -3.0, 3.0))
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
