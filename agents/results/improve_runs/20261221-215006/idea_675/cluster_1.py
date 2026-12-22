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


def _chunk_qnorm(Ztr, Zte, chunk=8, clip=2.5):
    """Rank-normalize each feature within consecutive blocks of 8 training rows
    (one child's segments when the rows lie in child order), map the block ranks
    to Gaussian quantiles; test rows are mapped independently through the global
    empirical CDF of the training columns, so a test group never depends on
    other test rows."""
    n, d = Ztr.shape
    tab8 = _quantile_table(chunk)
    tabN = _quantile_table(n)
    Qtr = np.empty((n, d))
    Qte = np.empty((len(Zte), d))
    full = (n // chunk) * chunk
    for j in range(d):
        col = Ztr[:, j]
        if full:
            C = col[:full].reshape(-1, chunk)
            order = np.argsort(C, axis=1, kind="stable")
            ranks = np.empty_like(order)
            rr = np.arange(C.shape[0])[:, None]
            ranks[rr, order] = np.arange(chunk)[None, :]
            Qtr[:full, j] = tab8[ranks].reshape(-1)
        if full < n:                      # leftover rows: global rank map
            srt = np.sort(col)
            pos = np.clip(np.searchsorted(srt, col[full:]), 0, n - 1)
            Qtr[full:, j] = tabN[pos]
        order = np.argsort(col, kind="stable")
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, n - 1)
        Qte[:, j] = tabN[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _chunk_qnorm(Ztr, Zte, 8, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
