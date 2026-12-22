import math
import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans


def _qnorm(Ztr, Zte, clip):
    N = len(Ztr)
    s2 = math.sqrt(2.0)
    tab = np.empty(N)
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
    d = Ztr.shape[1]
    Qtr = np.empty_like(Ztr)
    Qte = np.empty_like(Zte)
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        ranks = np.empty(N, dtype=np.int64)
        ranks[order] = np.arange(N)
        Qtr[:, j] = tab[ranks]
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Qte[:, j] = tab[pos]
    return np.clip(Qtr, -clip, clip), np.clip(Qte, -clip, clip)


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = np.abs(Ztr[:, None] - W[None]).sum(2).argmin(1), np.abs(Zte[:, None] - W[None]).sum(2).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    # first spectral pass
    w, U, dsum = top_vectors(S, 7)
    lab1, _ = kmeans(unit_rows(U), 7, seed)

    # second round: keep only within-group co-association, re-embed
    S2 = S * (lab1[:, None] == lab1[None, :])
    w2, U2, d2 = top_vectors(S2 + 1e-9, 7)
    lab2, cent2 = kmeans(unit_rows(U2), 7, seed)

    # test rows through the refined embedding, nearest refined centroid
    V2 = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d2 @ U2 / w2)
    return lab2, ((V2[:, None] - cent2[None]) ** 2).sum(2).argmin(1)
