import math
import numpy as np
from movement_lab import dist, top_vectors, unit_rows, kmeans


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


def cluster(Ztr, Zte, seed, knn=5, clip=2.5):
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    N = Ztr.shape[0]
    D = dist(Ztr, Ztr, manhattan=True)
    np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, axis=1, kind="stable")[:, :knn]
    A = np.zeros((N, N))
    A[np.arange(N)[:, None], idx] = 1.0
    A = np.maximum(A, A.T)
    s = A.sum(1)
    Q = A / np.outer(s, s)
    vals, vecs, scale = top_vectors(Q, 7)
    lab, C = kmeans(unit_rows(vecs), 7, seed)
    Dte = dist(Zte, Ztr, manhattan=True)
    nidx = np.argsort(Dte, axis=1, kind="stable")[:, :knn]
    gte = np.empty(len(Zte), dtype=int)
    for i in range(len(Zte)):
        gte[i] = int(np.bincount(lab[nidx[i]], minlength=8).argmax())
    return lab, gte