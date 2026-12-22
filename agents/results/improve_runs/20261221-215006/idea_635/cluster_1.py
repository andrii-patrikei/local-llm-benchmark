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


def _manhattan(A, B):
    return np.abs(A[:, None, :] - B[None, :, :]).sum(2)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr = np.asarray(gtr)
    labels = np.array(sorted(set(gtr.tolist())))
    L = len(labels)
    idx = {int(l): i for i, l in enumerate(labels)}
    gtr_i = np.array([idx[int(g)] for g in gtr])
    C = np.stack([Ztr[gtr_i == i].mean(0) for i in range(L)])
    for _ in range(2):                      # base refinement + "repeat once"
        D = _manhattan(Zte, C)
        nearest = D.argmin(1)
        dmin = D.min(1)
        med = np.median(dmin)
        conf = dmin < 0.5 * med
        parts_Z = [Ztr]
        parts_g = [gtr_i]
        if conf.any():
            parts_Z.append(Zte[conf])
            parts_g.append(nearest[conf])
        Zall = np.vstack(parts_Z)
        gall = np.concatenate(parts_g)
        C = np.stack([Zall[gall == i].mean(0) if (gall == i).any() else C[i]
                      for i in range(L)])
        gte = labels[_manhattan(Zte, C).argmin(1)]   # reassign all test rows
    return gtr, gte