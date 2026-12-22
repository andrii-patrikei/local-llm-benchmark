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


def _power_transform(Ztr, Zte):
    d = Ztr.shape[1]
    c = Ztr - Ztr.mean(0)
    m2 = (c ** 2).mean(0)
    m3 = (c ** 3).mean(0)
    sd = np.sqrt(m2)
    skew = np.where(sd > 1e-12, m3 / sd ** 3, 0.0)
    a = np.abs(skew)
    exp = np.ones(d)
    exp[a > 1.0] = 0.5
    exp[a > 2.0] = 1.0 / 3.0
    Ztr2 = np.sign(Ztr) * np.abs(Ztr) ** exp
    Zte2 = np.sign(Zte) * np.abs(Zte) ** exp
    return Ztr2, Zte2


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _power_transform(Ztr, Zte)
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)