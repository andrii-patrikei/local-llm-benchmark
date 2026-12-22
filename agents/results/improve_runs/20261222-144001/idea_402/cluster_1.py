import numpy as np
import som_core
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS, lattice, RRandom


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def _run(W, Z, G, pick, alpha, radius, clip):
    """One online SOM run on the given prototypes and indices, the article's schedule."""
    if som_core.lib() is not None:
        som_core.robust(W, np.ascontiguousarray(Z), G, np.ascontiguousarray(pick, dtype=np.int32),
                        alpha, radius, True, clip)
    else:
        S = len(pick)
        for s, i in enumerate(pick):
            f = s / S
            rad, a, e = radius * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
            b = np.abs(e).sum(1).argmin()
            near = G[b] <= (rad if rad >= 1 else 0.5)
            W[near] += a * np.clip(e[near], -clip, clip)
    return W


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    G = lattice(7)
    r0 = float(np.quantile(G, 2 / 3))
    clip = float(np.sqrt(Ztr.var(0, ddof=1).mean()))
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        # phase 1: a normal map, exactly as in the current method
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        # phase 2: retrain with a fresh replay sequence - fast, then slow replay
        r = RRandom(5000 + i)
        pick = (len(Ztr) * r.runif(60 * len(Ztr))).astype(np.int32)
        _run(W, Ztr, G, pick, (0.03, 0.01), r0, clip)
        _run(W, Ztr, G, np.tile(pick, 5), (0.005, 0.002), r0, clip)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W)
        selfc = np.bincount(a, minlength=len(W))
        L = L / np.sqrt(selfc[:, None] + 1) / np.sqrt(selfc[None, :] + 1)
        C = L + 0.5 * np.eye(len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)