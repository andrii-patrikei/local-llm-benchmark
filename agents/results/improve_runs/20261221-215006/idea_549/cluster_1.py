import math
import numpy as np
import movement_lab as ml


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


def _pc1_init(Z, n=64):
    Zc = Z - Z.mean(0)
    v = np.zeros(Z.shape[1])
    v[0] = 1.0
    for _ in range(50):
        v = Zc.T @ (Zc @ v)
        nv = np.linalg.norm(v)
        if nv == 0:
            break
        v = v / nv
    s = Zc @ v
    order = np.argsort(s, kind="stable")
    return order[np.round(np.linspace(0, len(Z) - 1, n)).astype(int)]


def _train_map_init(Winit, Z, seed, size, passes, alpha=(0.05, 0.01), robust=True):
    G = ml.lattice(size)
    W = Winit.copy()
    r = ml.RRandom(seed)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean())) if robust else 0.0
    if ml.som_core.lib() is not None:
        return ml.som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha,
                                  float(np.quantile(G, 2 / 3)), robust, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = (np.abs(e) if robust else e * e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * (np.clip(e[near], -clip, clip) if robust else e[near])
    return W


def _vote_links_init(Ztr, Zte, seed, maps=30, size=8, passes=100):
    idx = _pc1_init(Ztr, size * size)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = _train_map_init(Ztr[idx], Ztr, 1000 * seed + i, size, passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    return _vote_links_init(Ztr, Zte, seed)