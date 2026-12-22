import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    rng = np.random.default_rng(seed)
    n = Ztr.shape[1]
    subs = [rng.choice(n, 9, replace=False) for _ in range(5)]
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for cols in subs:
        A, B = Ztr[:, cols], Zte[:, cols]
        for i in range(6):
            W = train_map(A, 1000 * seed + i, 8, passes=100)
            a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
            C = links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
            d = np.sqrt(np.maximum(C.sum(1), 1))
            Q = C / d[:, None] / d
            S += Q[np.ix_(a, a)] / 30
            T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)