import numpy as np
from movement_lab import dist, vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
    # centroid of each training group, distance of each test row to its assigned centroid
    groups = np.unique(gtr)
    cents = np.array([Ztr[gtr == g].mean(0) for g in groups])
    d_c = np.abs(Zte - cents[np.minimum(gte, len(cents) - 1)]).sum(1)
    thr = np.median(d_c)
    # re-vote uncertain (far from centroid) test rows by 7 nearest training neighbours
    D = dist(Zte, Ztr)
    out = gte.copy()
    for i in np.where(d_c > thr)[0]:
        nn = np.argsort(D[i], kind="stable")[:7]
        vals, cnts = np.unique(gtr[nn], return_counts=True)
        out[i] = vals[cnts.argmax()]
    return gtr, out