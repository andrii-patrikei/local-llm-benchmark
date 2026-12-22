import math
import numpy as np
from movement_lab import train_map, links, dist, kmeans, GROUPS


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


def _unit(U):
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    C = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        C += L[np.ix_(a, a)] / maps
        T += L[np.ix_(b, a)] / maps
    rs = C.sum(1)
    Q = C / (rs[:, None] + rs[None, :] + 1.0)
    Q = _unit(Q)
    w, U = np.linalg.eigh(Q)
    w, U = w[-GROUPS:], U[:, -GROUPS:]
    lab, centres = kmeans(_unit(U), GROUPS, seed)
    Tn = _unit(T / (rs[None, :] + 1.0))
    V = _unit(Tn @ U / np.maximum(w, 1e-9))
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)