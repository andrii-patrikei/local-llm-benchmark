import numpy as np
from movement_lab import vote_links, lattice, dist, RRandom, links, top_vectors, unit_rows, kmeans, GROUPS
import movement_lab as ml


def train_map_fatigue(Z, seed, size=5, passes=1000, alpha=(0.05, 0.01)):
    """Robust online SOM as train_map, but a node that has won too often in the current pass
    is held back: the winner minimises d_j + 0.5 * s * (c_j / (mean(c) + 1) - 1)."""
    G, r = lattice(size), RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0 = float(np.quantile(G, 2 / 3))
    S, n = len(pick), len(Z)
    c = np.zeros(len(W))
    for s_idx, i in enumerate(pick):
        if s_idx % n == 0:
            c = np.zeros(len(W))
        f = s_idx / S
        rad, a = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f
        e = Z[i] - W
        d = np.abs(e).sum(1)
        mean_d = d.mean()
        penalty = 0.5 * mean_d * (c / (c.mean() + 1) - 1)
        b = (d + penalty).argmin()
        c[b] += 1
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map_fatigue(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
