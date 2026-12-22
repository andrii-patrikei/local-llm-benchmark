import math
import numpy as np
from movement_lab import train_map, dist, links, unit_rows, kmeans, GROUPS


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


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, iters=4, damp=0.3):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    C = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(L.sum(1), 1))
        Q = L / d[:, None] / d
        C += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    Cw = C
    U = w = None
    for it in range(iters):
        rs = np.maximum(Cw.sum(1), 1e-12)
        Q = Cw / np.outer(rs, rs)
        w, U = np.linalg.eigh(Q)
        U = unit_rows(U[:, -GROUPS:])
        lab, cen = kmeans(U, GROUPS, seed)
        if it < iters - 1:
            A = (lab[:, None] == lab[None, :]).astype(float)
            Cw = (1.0 - damp) * C + damp * (A @ A)
    rs = np.maximum(Cw.sum(1), 1e-12)
    Tq = T / np.outer(np.maximum(T.sum(1), 1e-12), rs)
    V = unit_rows(Tq @ U / w[-GROUPS:])
    gte = ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)
    return lab, gte