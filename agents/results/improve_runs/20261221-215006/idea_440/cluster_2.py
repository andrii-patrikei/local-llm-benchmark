import numpy as np
from math import erf, sqrt
from movement_lab import vote_links


def _ndtri_table(npts=8001, lim=6.0):
    """Inverse normal CDF as a lookup table computed at import time from math.erf."""
    x = np.linspace(-lim, lim, npts)
    p = np.array([0.5 * (1.0 + erf(t / sqrt(2.0))) for t in x])
    return p, x


_P, _X = _ndtri_table()


def _ndtri(p):
    return np.interp(np.clip(p, 1e-6, 1 - 1e-6), _P, _X)


def _qtransform(Ztr, Zte):
    """Empirical CDF of each training column mapped through the inverse normal CDF;
    test rows use the same training CDF (midpoint searchsorted)."""
    n, d = Ztr.shape
    Zq = np.empty_like(Ztr)
    Tq = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        s = np.sort(col)
        order = np.argsort(col, kind='stable')
        ranks = np.empty(n)
        ranks[order] = np.arange(1, n + 1)
        Zq[:, j] = _ndtri((ranks - 0.5) / n)
        x = Zte[:, j]
        left = np.searchsorted(s, x, side='left')
        right = np.searchsorted(s, x, side='right')
        Tq[:, j] = _ndtri(((left + right) * 0.5 + 0.5) / n)
    return Zq, Tq


def cluster(Ztr, Zte, seed):
    Zq, Tq = _qtransform(Ztr, Zte)
    return vote_links(Zq, Tq, seed, maps=30, size=8, passes=100)