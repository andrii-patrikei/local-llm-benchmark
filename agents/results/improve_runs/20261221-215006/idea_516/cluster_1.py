import math
import numpy as np
from movement_lab import (train_map, links, top_vectors, unit_rows, kmeans, dist,
                          read_links, GROUPS)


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


def _silhouette(g, D):
    """Mean Manhattan silhouette of the partition g under distances D."""
    k = int(g.max()) + 1
    if k < 2:
        return 0.0
    H = (g[:, None] == np.arange(k)[None, :]).astype(float)
    n = H.sum(0)
    sums = H.T @ D @ H
    a = np.zeros(len(g))
    b = np.full(len(g), np.inf)
    for i in range(k):
        rows = np.where(g == i)[0]
        if len(rows) <= 1:
            continue
        a[rows] = (sums[i, i] - n[i]) / (n[i] * (n[i] - 1))
        for j in range(k):
            if i == j:
                continue
            b[rows] = np.minimum(b[rows], sums[i, j] / (n[i] * n[j]))
    sil = np.where(np.isfinite(b), (b - a) / np.maximum(a, b), 0.0)
    return float(np.mean(np.where(np.isfinite(sil), sil, 0.0)))


def _weighted_vote(Ztr, Zte, seed, maps=30, size=8, passes=100):
    D = dist(Ztr, Ztr, True)
    parts = []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        g = read_links(Ztr, W, seed)[a]
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        parts.append((_silhouette(g, D), Q[np.ix_(a, a)], Q[np.ix_(b, a)]))
    w = np.array([max(s, 0.0) + 0.01 for s, _, _ in parts])
    w /= w.sum()
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for wj, (_, Qa, Qb) in zip(w, parts):
        S += wj * Qa
        T += wj * Qb
    ev, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / ev)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _weighted_vote(Ztr, Zte, seed)