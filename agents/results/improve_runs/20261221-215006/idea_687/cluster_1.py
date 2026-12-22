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


def _row_qnorm(Ztr, Zte, clip):
    d = Ztr.shape[1]
    tab = _quantile_table(d)

    def norm(A):
        order = np.argsort(A, axis=1, kind="stable")
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.arange(d)[None, :], axis=1)
        return np.clip(tab[ranks], -clip, clip)

    return norm(Ztr), norm(Zte)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _row_qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)