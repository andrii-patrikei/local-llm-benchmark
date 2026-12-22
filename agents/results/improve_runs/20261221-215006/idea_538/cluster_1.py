import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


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


def _coassoc(Ztr, Zte, seed, maps=30, size=8, passes=100):
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    d = None
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T, d


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T, d = _coassoc(Ztr, Zte, seed)
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # Laplacian smoothing of the training labels over the co-association graph
    A = S.copy()
    np.fill_diagonal(A, 0.0)
    nz = A[A > 0]
    thr = np.median(nz) if nz.size else 0.0
    Wm = np.where(A > thr, A, 0.0)
    deg = Wm.sum(1)
    b = np.zeros((len(Ztr), GROUPS))
    b[np.arange(len(Ztr)), lab] = 1.0
    G = b.copy()
    alpha = 0.3
    for _ in range(10):
        G = (b + alpha * (Wm @ G)) / (1.0 + alpha * deg[:, None])
    lab_smooth = G.argmax(1)
    # centroids in the spectral embedding from the smoothed labels
    cent = np.zeros((GROUPS, U.shape[1]))
    for j in range(GROUPS):
        m = lab_smooth == j
        if not m.any():
            m = lab == j
        cent[j] = U[m].mean(0) if m.any() else centres[j]
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    gte = ((V[:, None] - cent[None]) ** 2).sum(2).argmin(1)
    return lab_smooth, gte