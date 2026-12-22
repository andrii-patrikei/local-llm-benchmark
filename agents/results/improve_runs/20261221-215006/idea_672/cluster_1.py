import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, pam, kmeans, GROUPS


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
    ntr, nte = len(Ztr), len(Zte)
    maps, size, passes = 30, 8, 100

    # co-association of the 30 maps (same maps the first vote_links pass uses)
    S = np.zeros((ntr, ntr))
    T = np.zeros((nte, ntr))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    # first-pass groups, as vote_links reads them
    _, U, _ = top_vectors(S, GROUPS)
    gtr, _ = kmeans(unit_rows(U), GROUPS, seed)

    # refined co-association: bonus for same-group pairs, penalty for others
    C2 = S * np.where(gtr[:, None] == gtr[None, :], 1.5, 0.7)
    C2 = 0.5 * (C2 + C2.T)

    # spectral reading of the refined matrix: pam on unit-normalised eigenvectors
    _, U2, _ = top_vectors(C2, GROUPS)
    Uu = unit_rows(U2)
    gtr2 = pam(dist(Uu, Uu, False), GROUPS)

    # test rows: majority group among the 10 most co-associated training rows
    order = np.argsort(-T, axis=1, kind="stable")[:, :10]
    rows = np.arange(nte)[:, None]
    sel = T[rows, order]
    counts = np.zeros((nte, GROUPS))
    weights = np.zeros((nte, GROUPS))
    for g in range(GROUPS):
        m = gtr2[order] == g
        counts[:, g] = m.sum(1)
        weights[:, g] = (sel * m).sum(1)
    gte = (counts * 1e6 + weights).argmax(1)
    dead = T.sum(1) <= 0
    if dead.any():
        gte[dead] = gtr2[dist(Zte[dead], Ztr, False).argmin(1)]
    return gtr2, gte