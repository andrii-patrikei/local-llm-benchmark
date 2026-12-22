import math
import numpy as np
from movement_lab import top_vectors, unit_rows, kmeans, GROUPS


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
    D = np.abs(Ztr[:, None, :] - Ztr[None]).sum(2)
    sigma = float(np.median(D[np.triu_indices(len(D), 1)]))
    S = np.exp(-D * D / (2.0 * sigma * sigma))
    w, U, d = top_vectors(S, GROUPS)
    lab, C = kmeans(unit_rows(U), GROUPS, seed)
    Dt = np.abs(Zte[:, None, :] - Ztr[None]).sum(2)
    Wk = np.exp(-Dt * Dt / (2.0 * sigma * sigma))
    V = unit_rows(Wk / np.sqrt(np.maximum(Wk.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - C[None]) ** 2).sum(2).argmin(1)
