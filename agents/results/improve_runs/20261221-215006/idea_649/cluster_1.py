import math
import numpy as np
from movement_lab import train_map, dist, GROUPS, kmeans, top_vectors, unit_rows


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


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, frac=0.7):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    nn = size * size
    n_sub = int(round(frac * N))
    rng = np.random.default_rng(1000003 + seed)
    S = np.zeros((N, N))
    tr_pairs = np.empty((maps, N), dtype=np.int64)
    te_pairs = np.empty((maps, T), dtype=np.int64)
    for m in range(maps):
        sub = rng.choice(N, size=n_sub, replace=False)
        W = train_map(Ztr[sub], 1000 * seed + m, size, passes=passes)
        two = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        tr_pairs[m] = np.minimum(two[:, 0], two[:, 1]) * nn + np.maximum(two[:, 0], two[:, 1])
        twot = np.argsort(dist(Zte, W), axis=1)[:, :2]
        te_pairs[m] = np.minimum(twot[:, 0], twot[:, 1]) * nn + np.maximum(twot[:, 0], twot[:, 1])
        for p in np.unique(tr_pairs[m]):
            rows = np.where(tr_pairs[m] == p)[0]
            if len(rows) > 1:
                S[np.ix_(rows, rows)] += 1.0
    S /= maps
    w, U, dsum = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    votes = np.zeros((T, GROUPS))
    for m in range(maps):
        M = np.zeros((nn * nn, GROUPS))
        np.add.at(M, (tr_pairs[m], lab), 1)
        A = np.zeros((T, nn * nn))
        A[np.arange(T), te_pairs[m]] = 1.0
        votes += A @ M
    return lab, votes.argmax(1)