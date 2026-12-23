import numpy as np
from movement_lab import lattice, dist, links, top_vectors, kmeans, unit_rows, RRandom


def train_map_avg(Z, seed, size=5, passes=200, alpha=(0.05, 0.01), frac=0.3):
    """Same schedule, Manhattan winner and clipped pull as train_map (robust=True).
    The returned prototypes are the mean of the copies taken at the end of the last
    frac of the passes."""
    G, r = lattice(size), RRandom(seed)
    W = Z[[r.below(len(Z)) for _ in range(len(G))]].copy()
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    per = len(Z)
    keep_from = int(np.ceil(passes * (1 - frac)))
    acc, cnt = np.zeros_like(W), 0
    for p in range(passes):
        for s in range(p * per, (p + 1) * per):
            i = pick[s]
            f = s / S
            rad, a, e = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f, Z[i] - W
            b = np.abs(e).sum(1).argmin()
            near = G[b] <= (rad if rad >= 1 else 0.5)
            W[near] += a * np.clip(e[near], -clip, clip)
        if p >= keep_from:
            acc += W
            cnt += 1
    return acc / cnt


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map_avg(Ztr, 1000 * seed + i, size, passes=passes)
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
