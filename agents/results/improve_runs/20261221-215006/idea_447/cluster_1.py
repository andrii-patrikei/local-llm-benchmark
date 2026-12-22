import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    blocks = [np.arange(i * 8, (i + 1) * 8) for i in range(n // 8)] if n % 8 == 0 else [np.arange(n)]
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for m in range(30):
        rng = np.random.default_rng(seed * 100003 + m)
        keep = np.concatenate([np.delete(b, rng.integers(len(b))) for b in blocks])
        W = train_map(Ztr[keep], 1000 * seed + m, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
