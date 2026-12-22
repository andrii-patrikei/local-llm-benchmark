import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS

_A = np.array([-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
               1.383577518670787e+02, -3.066479806619772e+01, 2.506628277459239e+00])
_B = np.array([-5.447192701275939e+01, 1.615858368580409e+02, -1.556989798598866e+02,
               6.680131188771972e+01, -1.328068155288572e+01])
_C = np.array([-7.784894002430293e-03, -3.223964778383843e-01, -2.400758252278925e+00,
               -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00])
_D = np.array([7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
               3.754408661907416e+00])
PLO = 0.02425


def norm_ppf(p):
    """Acklam's inverse standard-normal CDF, vectorized (accuracy ~1e-9)."""
    p = np.asarray(p, float)
    out = np.empty_like(p)
    mid = (p > PLO) & (p < 1 - PLO)
    q = p[mid] - 0.5
    r = q * q
    out[mid] = (((((_A[0] * r + _A[1]) * r + _A[2]) * r + _A[3]) * r + _A[4]) * r + _A[5]) * q / \
               ((((_B[0] * r + _B[1]) * r + _B[2]) * r + _B[3]) * r + _B[4]) * r + 1)
    low = p <= PLO
    q = np.sqrt(-2 * np.log(p[low]))
    out[low] = (((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
               (((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1)
    high = p >= 1 - PLO
    q = np.sqrt(-2 * np.log(1 - p[high]))
    out[high] = -(((((_C[0] * q + _C[1]) * q + _C[2]) * q + _C[3]) * q + _C[4]) * q + _C[5]) / \
                (((_D[0] * q + _D[1]) * q + _D[2]) * q + _D[3]) * q + 1)
    return out


def quantile_transform(A, B, clipv=2.5):
    """Normal quantile (rank) transform of each column, fitted on A, applied to B."""
    n = len(A)
    outA = np.empty_like(A)
    outB = np.empty_like(B)
    for j in range(A.shape[1]):
        col = A[:, j]
        s = np.sort(col)
        left = np.searchsorted(s, col, 'left')
        right = np.searchsorted(s, col, 'right')
        rank = 0.5 * (left + right + 1)          # mid-rank, 1-based
        outA[:, j] = np.clip(norm_ppf(rank / (n + 1.0)), -clipv, clipv)
        tb = B[:, j]
        lo = np.searchsorted(s, tb, 'left')
        hi = np.searchsorted(s, tb, 'right')
        p = (lo + 0.5 * (hi - lo + 1)) / (n + 1.0)
        outB[:, j] = np.clip(norm_ppf(p), -clipv, clipv)
    return outA, outB


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = quantile_transform(Ztr, Zte)
    Ztr, Zte = whiten(Ztr, Zte)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W)
        selfc = np.bincount(a, minlength=len(W))
        L = L / np.sqrt(selfc[:, None] + 1) / np.sqrt(selfc[None, :] + 1)
        C = L + 0.5 * np.eye(len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)