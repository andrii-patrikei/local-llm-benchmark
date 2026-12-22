import math
import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS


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
    N, M = len(Ztr), len(Zte)
    S = np.zeros((N, N))
    T = np.zeros((M, N))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        two = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        a, b = two[:, 0], two[:, 1]
        te = np.argsort(dist(Zte, W), axis=1)[:, :2]
        tb, t2 = te[:, 0], te[:, 1]
        n = len(W)
        A = np.zeros((n, N))
        A[a, np.arange(N)] = 1.0
        B = np.zeros((n, N))
        B[b, np.arange(N)] = 1.0
        TA = np.zeros((n, M))
        TA[tb, np.arange(M)] = 1.0
        TB = np.zeros((n, M))
        TB[t2, np.arange(M)] = 1.0
        C = np.minimum(A.T @ A + 0.5 * (A.T @ B + B.T @ A), 1.0)
        U_ = np.minimum(TA.T @ A + 0.5 * (TA.T @ B + TB.T @ A), 1.0)
        S += C / maps
        T += U_ / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)