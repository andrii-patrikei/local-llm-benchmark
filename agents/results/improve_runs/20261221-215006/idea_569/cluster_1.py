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


def cluster(Ztr, Zte, seed, maps=30, keep=20, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    per = []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        dtr = dist(Ztr, W)
        a = dtr.argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        srt = np.sort(dtr, axis=1)
        q = float((srt[:, 1] - srt[:, 0]).mean())
        per.append((q, a, Q[np.ix_(a, a)], Q[np.ix_(b, a)]))
    sel = np.argsort([-p[0] for p in per])[:keep]
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for j in sel:
        _, a, Si, Ti = per[j]
        S += Si / keep
        T += Ti / keep
    dvec = np.sqrt(np.maximum(S.sum(1), 1e-12))
    w, U, _ = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dvec @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)