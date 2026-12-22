import math
import numpy as np
from movement_lab import vote_links, train_map, read_links, dist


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


def _agree(a, b):
    """Fraction of rows whose labels match under the best greedy label matching."""
    ids_a, ids_b = np.unique(a), np.unique(b)
    ov = np.zeros((len(ids_a), len(ids_b)))
    for i, x in enumerate(ids_a):
        for j, y in enumerate(ids_b):
            ov[i, j] = np.sum((a == x) & (b == y))
    tot, ua, ub = 0.0, set(), set()
    order = np.dstack(np.unravel_index(np.argsort(-ov, axis=None), ov.shape))[0]
    for i, j in order:
        if ov[i, j] == 0:
            break
        if i not in ua and j not in ub:
            ua.add(i)
            ub.add(j)
            tot += ov[i, j]
    return tot / len(a)


def _choose_maps(Ztr, seed, ms=(10, 20, 30, 40), nf=4):
    """Split the rows into nf folds; on each, train 40 maps on the rest and read them
    spectrally; the ensemble size with the highest mean pairwise agreement wins."""
    rng = np.random.default_rng(987654321 + seed)
    parts = np.array_split(rng.permutation(len(Ztr)), nf)
    base = 555000 + seed
    tot = {m: 0.0 for m in ms}
    for f in range(nf):
        H = parts[f]
        T = np.setdiff1d(np.arange(len(Ztr)), H)
        ZT = Ztr[T]
        labs = []
        for i in range(ms[-1]):
            W = train_map(ZT, base + i, 8, passes=100)
            labs.append(read_links(ZT, W, base + i)[dist(Ztr[H], W).argmin(1)])
        for m in ms:
            s = c = 0
            for i in range(m):
                for j in range(i + 1, m):
                    s += _agree(labs[i], labs[j])
                    c += 1
            tot[m] += s / c
    best_m, best_v = ms[0], -1.0
    for m in ms:
        if tot[m] > best_v:
            best_v, best_m = tot[m], m
    return best_m


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return vote_links(Ztr, Zte, seed, maps=_choose_maps(Ztr, seed), size=8, passes=100)