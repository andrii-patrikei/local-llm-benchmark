import math
import numpy as np
import movement_lab as ml

_SQ2 = math.sqrt(2.0)


def _build_grid(M=4001, eps=1e-4):
    """Normal quantiles on a fine probability grid (bisection on Phi)."""
    us = np.linspace(eps, 1.0 - eps, M)
    zs = np.empty(M)
    for i in range(M):
        p = us[i]
        lo, hi = -9.0, 9.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if 0.5 * math.erfc(-mid / _SQ2) < p:
                lo = mid
            else:
                hi = mid
        zs[i] = 0.5 * (lo + hi)
    return us, zs


_GRID_U, _GRID_Z = _build_grid()


def _ppf(u):
    return np.interp(u, _GRID_U, _GRID_Z)


def qtransform(Xtr, Xte, eps=1e-4):
    """Per feature: training values -> empirical CDF (average ranks) -> normal scores;
    test values -> same map by interpolation between the training sorted values."""
    Xtr = np.asarray(Xtr, dtype=float)
    Xte = np.asarray(Xte, dtype=float)
    n, d = Xtr.shape
    Ztr = np.empty_like(Xtr)
    Zte = np.empty_like(Xte)
    for j in range(d):
        s = np.sort(Xtr[:, j])
        u_tr = 0.5 * (np.searchsorted(s, Xtr[:, j], 'left')
                      + np.searchsorted(s, Xtr[:, j], 'right')) / n
        Ztr[:, j] = _ppf(np.clip(u_tr, eps, 1.0 - eps))
        u_te = 0.5 * (np.searchsorted(s, Xte[:, j], 'left')
                      + np.searchsorted(s, Xte[:, j], 'right')) / n
        Zte[:, j] = _ppf(np.clip(u_te, eps, 1.0 - eps))
    return Ztr, Zte


def cluster(Ztr, Zte, seed):
    Ztr, Zte = qtransform(Ztr, Zte)
    return ml.vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)