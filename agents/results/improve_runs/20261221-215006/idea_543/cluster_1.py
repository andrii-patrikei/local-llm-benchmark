import math
import numpy as np
from movement_lab import train_map, pam, dist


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


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, clip=2.5):
    Ztr, Zte = _qnorm(Ztr, Zte, clip)
    N, K = Ztr.shape[0], size * size
    S = np.zeros((N, N))
    rows = np.arange(N)
    for m in range(maps):
        W = train_map(Ztr, 1000 * seed + m, size, passes=passes)
        two = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        B = np.zeros((N, K))
        B[rows, two[:, 0]] = 1.0
        B[rows, two[:, 1]] = 1.0
        S += B @ B.T
    D = np.maximum(2.0 * maps - 2.0 * S, 0.0)
    np.fill_diagonal(D, 0.0)
    lab = pam(D, 7)
    med = []
    for g in range(7):
        idx = np.where(lab == g)[0]
        if len(idx) == 0:
            continue
        med.append(idx[int(D[np.ix_(idx, idx)].sum(1).argmin())])
    med = np.array(med)
    gte = lab[med][dist(Zte, Ztr[med]).argmin(1)]
    return lab, gte
