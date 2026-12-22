import math
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist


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


def cluster(Ztr, Zte, seed, K=10, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, K)
    Un = unit_rows(U)
    lab10, C10 = kmeans(Un, K, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte10 = ((V[:, None] - C10[None]) ** 2).sum(2).argmin(1)
    # merge the K groups down to 7 by closest centroid distance
    merge = np.arange(K)
    active = sorted(set(lab10.tolist()))
    cen = {c: Un[lab10 == c].mean(0) if (lab10 == c).any() else C10[c] for c in active}
    while len(active) > 7:
        ids = np.array(active)
        P = np.stack([cen[c] for c in ids])
        D = ((P[:, None] - P[None]) ** 2).sum(2)
        np.fill_diagonal(D, np.inf)
        p, q = np.unravel_index(D.argmin(), D.shape)
        a, b = ids[p], ids[q]
        merge[b] = a
        cen[a] = Un[lab10 == a].mean(0)
        active = [c for c in active if c != b]
    while True:
        nxt = merge[merge]
        if np.array_equal(nxt, merge):
            break
        merge = nxt
    gtr = merge[lab10]
    gte = merge[gte10]
    _, inv = np.unique(np.concatenate([gtr, gte]), return_inverse=True)
    return inv[:len(gtr)], inv[len(gtr):]