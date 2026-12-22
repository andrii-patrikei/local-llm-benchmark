import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    k = 12
    Dtt = dist(Ztr, Ztr)                                  # Manhattan, training rows only
    thresh = np.partition(Dtt, k, axis=1)[:, k]           # distance to the k-th nearest training row
    At = (Dtt <= thresh[:, None]) & (Dtt <= thresh[None, :])   # mutual kNN graph among training rows
    np.fill_diagonal(At, False)
    Dte = dist(Zte, Ztr)
    tthr = np.partition(Dte, k, axis=1)[:, k]
    E = (Dte <= tthr[:, None]) & (Dte <= thresh[None, :])      # mutual test<->train edges
    out = gte.copy()
    for t in range(len(Zte)):
        hop1 = np.flatnonzero(E[t])                      # mutual training neighbours of the test row
        if len(hop1):
            hop2 = np.flatnonzero(At[hop1].any(0))       # their mutual training neighbours
            cand = np.union1d(hop1, hop2)
            counts = np.bincount(gtr[cand], minlength=8)
            out[t] = int(np.flatnonzero(counts == counts.max())[0])   # tie: lowest label
    return gtr, out