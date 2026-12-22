import math
import numpy as np
import movement_lab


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


def _train_map_init(Z, W0, seed, size=8, passes=100):
    """Robust online SOM started from given prototypes W0 (movement_lab's schedule)."""
    G = movement_lab.lattice(size)
    r = movement_lab.RRandom(seed)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3))
    som = movement_lab.som_core
    if som.lib() is not None:
        return som.robust(W0.copy(), np.ascontiguousarray(Z), G, pick, (0.05, 0.01), r0, True, clip)
    W = W0.copy()
    for s, i in enumerate(pick):
        f = s / len(pick)
        rad, a = r0 * (1 - f), 0.05 - (0.05 - 0.01) * f
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += np.clip(e[near], -clip, clip)
    return W


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    maps, size, n = 50, 8, len(Ztr)
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    rng = np.random.default_rng(seed * 1000 + 12345)
    for i in range(maps):
        W = _train_map_init(Ztr, Ztr[rng.choice(n, size * size, replace=False)],
                            seed * 1000 + i, size, 100)
        a, b = movement_lab.dist(Ztr, W).argmin(1), movement_lab.dist(Zte, W).argmin(1)
        C = movement_lab.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = movement_lab.top_vectors(S, 7)
    lab, centres = movement_lab.kmeans(movement_lab.unit_rows(U), 7, seed)
    V = movement_lab.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)