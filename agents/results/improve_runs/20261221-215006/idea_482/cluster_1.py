import numpy as np
from movement_lab import RRandom, lattice, links, dist, kmeans, top_vectors, unit_rows, GROUPS


def _som(Z, W, seed, size, passes, alpha):
    """The article's robust online SOM (Manhattan winner, pull clipped at one sd),
    starting from the prototypes W that are given."""
    G, r = lattice(size), RRandom(seed)
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def _random_init(Z, seed, size):
    r = RRandom(seed)
    return Z[[r.below(len(Z)) for _ in range(size * size)]].copy()


def _co_association(Z, T, W0, maps, seed0, size, passes, alpha):
    """Mean over `maps` robust maps of the normalized link matrix between segments:
    S[i, j] for two training rows, V[k, i] for a test row and a training row."""
    n = len(Z)
    S = np.zeros((n, n))
    V = np.zeros((len(T), n))
    for i in range(maps):
        W = _random_init(Z, seed0 + i, size) if W0 is None else W0.copy()
        _som(Z, W, seed0 + i, size, passes, alpha)
        a, b = dist(Z, W).argmin(1), dist(T, W).argmin(1)
        C = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1.0))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)]
        V += Q[np.ix_(b, a)]
    return S / maps, V / maps


def cluster(Ztr, Zte, seed):
    Z, T = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)

    # stage 1: coarse maps (size 6), their co-association matrix
    S1, V1 = _co_association(Z, T, None, 15, 1000 * seed + 500, 6, 150, (0.05, 0.01))
    C1 = (S1 + S1.T) / 2.0

    # stage 2: the coarse structure guides the prototypes of the fine grid
    U = unit_rows(top_vectors(C1, GROUPS)[1])
    lab, _ = kmeans(U, 64, seed, starts=5, rounds=50)
    counts = np.bincount(lab, minlength=64)
    W0 = np.empty((64, Z.shape[1]))
    for f in range(64):
        rows = np.where(lab == f)[0]
        W0[f] = Z[rows].mean(0) if len(rows) else Z[int(C1.sum(1).argmax())]

    S2, V2 = _co_association(Z, T, W0, 15, 2000 * seed + 700, 8, 100, (0.03, 0.005))

    # all 30 matrices together, standard spectral reading
    S, V = (S1 + S2) / 2.0, (V1 + V2) / 2.0
    w, Us, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(Us), GROUPS, seed)
    P = unit_rows(V / np.sqrt(np.maximum(V.sum(1), 1e-12))[:, None] / d @ Us / w)
    return lab, ((P[:, None] - centres[None]) ** 2).sum(2).argmin(1)