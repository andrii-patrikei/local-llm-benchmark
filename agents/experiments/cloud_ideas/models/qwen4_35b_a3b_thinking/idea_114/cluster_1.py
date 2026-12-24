import numpy as np
import som_core
from movement_lab import lattice, links, top_vectors, unit_rows, kmeans, dist, GROUPS, RRandom


def fps_rows(Z, n):
    """Farthest-point sampling: farthest row from the column mean, then the rows with the
    largest smallest Manhattan distance to the chosen ones."""
    d = np.abs(Z - Z.mean(0)).sum(1)
    chosen = [int(d.argmax())]
    mind = np.abs(Z - Z[chosen[0]]).sum(1)
    mind[chosen[0]] = -1.0
    for _ in range(1, n):
        i = int(mind.argmax())
        chosen.append(i)
        mind = np.minimum(mind, np.abs(Z - Z[i]).sum(1))
        mind[i] = -1.0
    return np.array(chosen)


def fps_train_map(Z, seed, size, passes, alpha=(0.05, 0.01)):
    """train_map's robust loop, but prototypes start on FPS rows with small noise."""
    G, r = lattice(size), RRandom(seed)
    n = len(G)
    chosen = fps_rows(Z, n)
    W = Z[chosen] + 0.05 * np.random.default_rng(seed).standard_normal((n, Z.shape[1]))
    for _ in range(n):
        r.below(len(Z))                      # keep train_map's pick sequence
    pick = (len(Z) * r.runif(passes * len(Z))).astype(np.int32)
    clip = float(np.sqrt(Z.var(0, ddof=1).mean()))
    if som_core.lib() is not None:
        return som_core.robust(np.ascontiguousarray(W), np.ascontiguousarray(Z),
                               np.ascontiguousarray(G), np.ascontiguousarray(pick),
                               alpha, float(np.quantile(G, 2 / 3)), True, clip)
    r0, S = float(np.quantile(G, 2 / 3)), len(pick)
    for s, i in enumerate(pick):
        f = s / S
        rad, a = r0 * (1 - f), alpha[0] - (alpha[0] - alpha[1]) * f
        e = Z[i] - W
        b = np.abs(e).sum(1).argmin()
        near = G[b] <= (rad if rad >= 1 else 0.5)
        W[near] += a * np.clip(e[near], -clip, clip)
    return W


def vote_fps(Ztr, Zte, seed, maps=20, size=7, passes=200):
    """vote_links with FPS-initialized prototypes."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = fps_train_map(Ztr, 1000 * seed + i, size, passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_fps(Ztr, Zte, seed)