import math
import numpy as np
from movement_lab import top_vectors, unit_rows, kmeans, dist, GROUPS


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


def cluster(Ztr, Zte, seed):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Qtr), len(Qte)
    # mutual k-NN graph (Manhattan, k=15) on the training rows: the co-association
    D = dist(Qtr, Qtr, True)
    np.fill_diagonal(D, np.inf)
    k = 15
    nb = np.argsort(D, 1)[:, :k]
    A = np.zeros((n, n))
    A[np.repeat(np.arange(n), k), nb.ravel()] = 1.0
    S = A * A.T
    w, U, d = top_vectors(S + 1e-9, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # test rows linked to their 15 nearest training rows (each row on its own)
    Dt = dist(Qte, Qtr, True)
    nbt = np.argsort(Dt, 1)[:, :k]
    T = np.zeros((m, n))
    T[np.repeat(np.arange(m), k), nbt.ravel()] = 1.0
    tr = T.sum(1)
    V = unit_rows(T / np.sqrt(np.maximum(tr, 1e-12))[:, None] / d @ U / w)
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    zero = tr <= 0
    if zero.any():
        gte[zero] = lab[Dt[zero].argmin(1)]
    return lab, gte