import numpy as np
from movement_lab import vote_links

_A = [-3.969683028665242e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518670781e+02, -3.066479806614716e+01, 2.506628238847873e+00]
_B = [-5.447192701275938e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01]
_C = [-7.784894002459106e-03, -3.223964580411365e-01, -2.400758590596819e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163975229935e+00]
_D = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00]


def _norminv(p):
    """Acklam's inverse normal CDF approximation, vectorized (no scipy)."""
    p = np.asarray(p, dtype=float)
    x = np.empty_like(p)
    pl, ph = 0.02425, 1.0 - 0.02425
    lo = p < pl
    hi = p > ph
    mid = ~(lo | hi)
    q = p[mid] - 0.5
    r = q * q
    num = (((((_A[0]*r+_A[1])*r+_A[2])*r+_A[3])*r+_A[4])*r+_A[5])*q
    den = ((((_B[0]*r+_B[1])*r+_B[2])*r+_B[3])*r+_B[4])*r + 1.0
    x[mid] = num / den
    if lo.any():
        q = np.sqrt(-2.0*np.log(p[lo]))
        num = (((((_C[0]*q+_C[1])*q+_C[2])*q+_C[3])*q+_C[4])*q+_C[5])
        den = (((_D[0]*q+_D[1])*q+_D[2])*q+_D[3])*q + 1.0
        x[lo] = num / den
    if hi.any():
        q = np.sqrt(-2.0*np.log(1.0-p[hi]))
        num = (((((_C[0]*q+_C[1])*q+_C[2])*q+_C[3])*q+_C[4])*q+_C[5])
        den = (((_D[0]*q+_D[1])*q+_D[2])*q+_D[3])*q + 1.0
        x[hi] = -num / den
    return x


def _qnorm(Ztr, Zte, clip=2.5):
    N, d = Ztr.shape
    Qtr = np.empty_like(Ztr, dtype=float)
    Qte = np.empty_like(Zte, dtype=float)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = _norminv((ranks + 0.5) / N)
        pos = np.searchsorted(col[order], Zte[:, j])
        pos = np.clip(pos, 0, N - 1)
        Qte[:, j] = _norminv((pos + 0.5) / N)
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)