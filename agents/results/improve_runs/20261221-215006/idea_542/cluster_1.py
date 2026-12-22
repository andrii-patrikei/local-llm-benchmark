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
    maps, size, passes = 30, 8, 100
    n_tr, n_te = len(Ztr), len(Zte)
    S, T = np.zeros((n_tr, n_tr)), np.zeros((n_te, n_tr))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # iterative label propagation for test placement
    L = np.zeros((n_tr, GROUPS))
    L[np.arange(n_tr), lab] = 1.0          # training labels held fixed (hard constraint)
    k = min(20, n_tr)
    idx = np.argpartition(-T, k - 1, axis=1)[:, :k]
    rows = np.arange(n_te)[:, None]
    wts = T[rows, idx]
    order = np.argsort(-wts, axis=1, kind="stable")
    idx = np.take_along_axis(idx, order, 1)
    wts = np.maximum(np.take_along_axis(wts, order, 1), 0.0)
    Wsum = wts.sum(1, keepdims=True)
    Mn = np.divide(wts, Wsum, out=np.zeros_like(wts), where=Wsum > 0)
    P0 = T @ L                              # direct label vote per test row
    P0 = np.divide(P0, P0.sum(1, keepdims=True), out=np.zeros_like(P0),
                    where=P0.sum(1, keepdims=True) > 0)
    P = P0.copy()
    alpha = 0.5
    for _ in range(10):                     # 10 rounds
        nbr = (Mn[:, :, None] * L[idx]).sum(1)   # top-20 neighbour average
        P = alpha * nbr + (1.0 - alpha) * P0
    gte = P.argmax(1)
    dead = T.sum(1) <= 0
    if dead.any():
        V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
        gte[dead] = ((V[dead, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte