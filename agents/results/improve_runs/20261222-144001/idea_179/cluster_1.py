import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    rng = np.random.default_rng(1000 * seed + 7)
    perm = rng.permutation(Ztr.shape[1])
    halves = [(Ztr[:, perm[:14]], Zte[:, perm[:14]]),
              (Ztr[:, perm[14:]], Zte[:, perm[14:]])]
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        A, B = halves[i % 2]
        W = train_map(A, 1000 * seed + i, 7, passes=200)
        a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
        C = links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)]
        T += Q[np.ix_(b, a)]
    S /= 20.0
    T /= 20.0
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)