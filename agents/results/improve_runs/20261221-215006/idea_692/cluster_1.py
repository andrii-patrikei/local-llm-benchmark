import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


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
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, M = len(Ztr), len(Zte)
    Cs, As, Bs, goods = [], [], [], []
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        D = dist(Ztr, W)
        order = np.argsort(D, axis=1)
        a = order[:, 0]
        gap = D[np.arange(N), order[:, 1]] - D[np.arange(N), order[:, 0]]
        goods.append(int((gap > 0.5).sum()))          # rows with a clear winner
        As.append(a)
        Bs.append(dist(Zte, W).argmin(1))
        Cs.append(links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W))))
    g = np.array(goods, dtype=float)
    w = np.exp(-0.5 * (N - g) / N)                    # per-map quality weights
    w /= w.sum()
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(30):
        C = Cs[i]
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        a = As[i]
        S += w[i] * Q[np.ix_(a, a)]
        T += w[i] * Q[np.ix_(Bs[i], a)]
    wv, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / wv)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)