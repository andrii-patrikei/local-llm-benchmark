import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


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


def _ari(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    _, A = np.unique(a, return_inverse=True)
    _, B = np.unique(b, return_inverse=True)
    cont = np.zeros((A.max() + 1, B.max() + 1))
    np.add.at(cont, (A, B), 1)
    n = len(a)
    c2 = lambda x: (x * (x - 1) // 2).astype(float)
    sum_ij = c2(cont.ravel()).sum()
    sum_a = c2(cont.sum(1)).sum()
    sum_b = c2(cont.sum(0)).sum()
    exp = sum_a * sum_b / (n * (n - 1) / 2.0)
    den = 0.5 * (sum_a + sum_b) - exp
    if den <= 0:
        return 1.0 if abs(sum_ij - exp) < 1e-9 else 0.0
    return (sum_ij - exp) / den


BATCH = 10
MAX_BATCHES = 5
STOP_ARI = 0.90


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    S = np.zeros((N, N))
    Tm = np.zeros((T, N))
    prev = None
    for b in range(MAX_BATCHES):
        Sb = np.zeros((N, N))
        Tb = np.zeros((T, N))
        for i in range(BATCH):
            W = train_map(Ztr, 1000 * seed + 10 * b + i, 8, passes=100)
            a, c = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
            C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            Sb += Q[np.ix_(a, a)]
            Tb += Q[np.ix_(c, a)]
        lab = kmeans(unit_rows(top_vectors(Sb, GROUPS)[1]), GROUPS, seed)[0]
        if prev is not None and _ari(prev, lab) < STOP_ARI:
            break
        prev = lab
        S += Sb
        Tm += Tb
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tm / np.sqrt(np.maximum(Tm.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)