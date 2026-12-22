import math
import numpy as np
from movement_lab import vote_links, dist


def _ndtri_table(n):
    """Inverse standard-normal CDF at (1..n)/(n+1), by bisection on math.erf."""
    p = np.arange(1, n + 1) / (n + 1.0)
    lo = np.full(n, -8.0)
    hi = np.full(n, 8.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * (1.0 + np.vectorize(math.erf)(mid / math.sqrt(2.0)))
        less = cdf < p
        lo = np.where(less, mid, lo)
        hi = np.where(less, hi, mid)
    return 0.5 * (lo + hi)


def _quantile(Ztr, Zte):
    """Empirical-quantile transform: rank/(n+1) -> normal quantile, CDF from training rows only."""
    n = Ztr.shape[0]
    table = _ndtri_table(n)
    order = np.argsort(Ztr, axis=0)
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(n)[:, None], axis=0)
    out_tr = table[ranks]
    out_te = np.empty_like(Zte)
    for j in range(Ztr.shape[1]):
        s = np.sort(Ztr[:, j])
        r = np.clip(np.searchsorted(s, Zte[:, j]), 0, n - 1)
        out_te[:, j] = table[r]
    return out_tr, out_te


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _quantile(np.ascontiguousarray(Ztr), np.ascontiguousarray(Zte))
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr = np.asarray(gtr)
    gte = gtr[dist(Zte, Ztr, True).argmin(1)]   # 1-NN placement in the transformed space
    return gtr, gte