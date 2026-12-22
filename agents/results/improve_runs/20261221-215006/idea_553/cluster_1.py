import math
import numpy as np
from movement_lab import vote_links, train_map, dist, read_links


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
    maps, size, passes, G = 30, 8, 100, 7
    gtr, _ = vote_links(Ztr, Zte, seed, maps=maps, size=size, passes=passes)
    votes = np.zeros((len(Zte), G))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        lab = read_links(Ztr, W, seed)
        a = lab[dist(Ztr, W).argmin(1)]
        b = lab[dist(Zte, W).argmin(1)]
        ov = np.zeros((G, G), int)
        np.add.at(ov, (gtr, a), 1)
        mapg = np.full(G, -1, int)
        order = np.argsort(-ov, axis=None)
        taken = set()
        for idx in order:
            c, g = divmod(int(idx), G)
            if ov[c, g] == 0:
                break
            if c in taken:
                continue
            mapg[g] = c
            taken.add(c)
        for g in range(G):
            if mapg[g] < 0:
                mapg[g] = int(ov[:, g].argmax())
        votes[np.arange(len(Zte)), mapg[b]] += 1
    return gtr, votes.argmax(1)