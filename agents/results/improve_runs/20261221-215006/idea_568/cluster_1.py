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


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    d = Ztr.shape[1]
    Sw = np.zeros((d, d))
    ntot = 0
    for g in np.unique(gtr):
        Xg = Ztr[gtr == g]
        n = len(Xg)
        if n > 1:
            Sw += np.cov(Xg, rowvar=False) * (n - 1)
            ntot += n - 1
    if ntot > 0:
        Sw /= ntot
    Sinv = np.linalg.pinv(Sw)
    gs = np.unique(gtr)
    cent = np.stack([Ztr[gtr == g].mean(0) for g in gs])
    diff = Zte[:, None, :] - cent[None, :, :]
    dist = np.einsum('nki,ij,nkj->nk', diff, Sinv, diff)
    gte = dist.argmin(1)
    return gtr, gte