import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    # median Manhattan distance of every training row to the other rows of each group
    groups = np.unique(gtr)
    n = len(Ztr)
    D = dist(Ztr, Ztr)
    M = np.full((n, len(groups)), np.inf)
    for gi in range(len(groups)):
        idx = np.where(gtr == groups[gi])[0]
        pos = {int(r): p for p, r in enumerate(idx)}
        for i in idx:
            M[int(i), gi] = np.median(np.delete(D[int(i), idx], pos[int(i)]))
        others = np.setdiff1d(np.arange(n), idx)
        if len(others):
            M[others, gi] = np.median(D[np.ix_(others, idx)], axis=1)
    # ratio of the within-group median distance to the group's own median distance
    base = np.array([np.median(M[gtr == g, gi]) for gi, g in enumerate(groups)])
    fin = np.isfinite(base)
    glob = float(np.median(M[np.isfinite(M)])) if np.isfinite(M).any() else 1.0
    base = np.where(fin, base, glob)
    gtr = groups[(M / base).argmin(1)]
    return gtr, gte
