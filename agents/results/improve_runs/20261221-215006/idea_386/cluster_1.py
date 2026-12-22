import numpy as np
import som_core
from movement_lab import lattice, dist, links, top_vectors, unit_rows, kmeans, GROUPS, RRandom


def _robust_map(Z, seed, size, W0=None, passes=100, alpha=(0.05, 0.01)):
    """Robust online SOM (the article's schedule); W0 = optional initial prototypes."""
    G, r = lattice(size), RRandom(seed)
    W = np.array(Z[[r.below(len(Z)) for _ in range(len(G))]] if W0 is None else W0, dtype=np.float64)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    radius = float(np.quantile(G, 2 / 3))
    if som_core.lib() is not None:
        return som_core.robust(W, np.ascontiguousarray(Z), G, pick, alpha, radius, True, clip)
    r0, S = radius, len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def _accum(Z, Zte, Ws):
    """Segment co-association matrices (S for train, T for test), averaged over prototypes."""
    S = np.zeros((len(Z), len(Z)))
    T = np.zeros((len(Zte), len(Z)))
    for W in Ws:
        a = dist(Z, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / len(Ws)
        T += Q[np.ix_(b, a)] / len(Ws)
    return S, T


def _read(S, T, seed):
    w, U, d = top_vectors(S, GROUPS)
    lab, cen = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - cen[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

    # stage 1: coarse maps (size 7), random prototypes
    Ws_c = [_robust_map(Ztr, 1000 * seed + i, 7, passes=100) for i in range(15)]
    S_c, T_c = _accum(Ztr, Zte, Ws_c)

    # coarse spectral reading -> 7 groups of segments -> centroids
    w, U, d = top_vectors(S_c, GROUPS)
    lab_c, _ = kmeans(unit_rows(U), GROUPS, seed)
    centres = np.stack([Ztr[lab_c == g].mean(0) if (lab_c == g).any() else Ztr.mean(0)
                        for g in range(GROUPS)])

    # stage 2: fine maps (size 8) seeded at the coarse centroids, spread over grid anchors
    G = lattice(8)
    chosen = [0]
    while len(chosen) < GROUPS:
        chosen.append(int(np.min(G[chosen], axis=0).argmax()))
    assign = G[np.ix_(np.arange(len(G)), np.array(chosen))].argmin(1)
    Ws_f = [_robust_map(Ztr, 2000 * seed + i, 8, W0=centres[assign], passes=100) for i in range(15)]
    S_f, T_f = _accum(Ztr, Zte, Ws_f)

    # average the two sets of co-association matrices, read spectrally
    return _read((S_c + S_f) / 2, (T_c + T_f) / 2, seed)