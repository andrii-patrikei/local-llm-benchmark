import math
import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans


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


def _block_co(Zb, Tb, seed, maps=30, size=8, passes=100):
    """Co-association matrices of the map-vote pipeline on one block of columns."""
    S = np.zeros((len(Zb), len(Zb)))
    T = np.zeros((len(Tb), len(Zb)))
    for i in range(maps):
        W = train_map(Zb, 1000 * seed + i, size, passes=passes)
        a, b = dist(Zb, W).argmin(1), dist(Tb, W).argmin(1)
        C = links(Zb, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def cluster(Ztr, Zte, seed):
    Qtr, Qte = _qnorm(Ztr, Zte, 2.5)
    edges = [0, 5, 11, 16, 21, 27]
    weights = [1.0] * 5
    C = np.zeros((len(Qtr), len(Qtr)))
    Tc = np.zeros((len(Qte), len(Qtr)))
    for b in range(5):
        lo, hi = edges[b], edges[b + 1]
        Sb, Tb = _block_co(Qtr[:, lo:hi], Qte[:, lo:hi], seed)
        C += weights[b] * Sb / max(np.linalg.norm(Sb), 1e-12)
        Tc += weights[b] * Tb / max(np.linalg.norm(Tb), 1e-12)
    w, U, ds = top_vectors(C, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(Tc / np.sqrt(np.maximum(Tc.sum(1), 1e-12))[:, None] / ds @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
