import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    X = np.vstack([Ztr, Zte])
    n, ntr = len(X), len(Ztr)
    D = dist(X, X)                                   # Manhattan on all rows
    k = 12
    thresh = np.partition(D, k, axis=1)[:, k]        # k-th smallest distance
    A = (D <= thresh[:, None]) & (D <= thresh[None, :])   # mutual kNN edges
    np.fill_diagonal(A, False)
    out = gte.copy()
    for t in range(n - ntr):
        i = ntr + t
        hop1 = np.flatnonzero(A[i])
        hop2 = np.flatnonzero(A[hop1].any(0))
        cand = np.union1d(hop1[hop1 < ntr], hop2[hop2 < ntr])   # training rows within 2 hops
        if len(cand):
            counts = np.bincount(gtr[cand], minlength=8)
            out[t] = int(np.flatnonzero(counts == counts.max())[0])   # tie: lowest label
    return gtr, out