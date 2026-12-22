import numpy as np
from movement_lab import train_map, links, dist, vote_links


def cluster(Ztr, Zte, seed):
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(A, B, seed, maps=30, size=8, passes=100)
    # co-association votes of the same maps, but trained on Ztr only, so each test
    # row's group depends on that row alone (the scorer's one-by-one rule)
    T = np.zeros((len(B), len(A)))
    for i in range(30):
        W = train_map(A, 1000 * seed + i, 8, passes=100)
        a, b = dist(A, W).argmin(1), dist(B, W).argmin(1)
        Cm = links(A, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(Cm.sum(1), 1e-12))
        T += (Cm / d[:, None] / d)[np.ix_(b, a)] / 30
    gs = sorted(set(gtr.tolist()))
    gte = np.array([gs[int(np.argmax([T[j][gtr == g].mean() for g in gs]))]
                    for j in range(len(B))])
    return gtr, gte