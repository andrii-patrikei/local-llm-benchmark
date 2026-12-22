import numpy as np
from movement_lab import vote_links


def _ndtri(p):
    """Vectorized inverse normal CDF (Acklam's rational approximation)."""
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1 - 1e-9)
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518670781e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447163602121096e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964776063624e-01, -2.400758608854067e-02,
         -2.549732539343734e-03, 4.374664141464968e-06, 2.938163974346506e-07]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e-02,
         3.754408661907416e-04]
    plow, phigh = 0.02425, 1 - 0.02425
    out = np.empty_like(p)
    lo = p < plow
    hi = p > phigh
    mid = ~lo & ~hi
    q = np.sqrt(-2 * np.log(p[lo]))
    out[lo] = (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
              ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    q = np.sqrt(-2 * np.log(1 - p[hi]))
    out[hi] = -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
    qq = p[mid] - 0.5
    r = qq * qq
    out[mid] = (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * qq / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)
    return out


def _qtransform(Ztr, Zte):
    """Empirical CDF of each training column, mapped through the inverse normal CDF;
    test rows are placed with the same training CDF (midpoint searchsorted)."""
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