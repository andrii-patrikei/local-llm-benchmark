import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    """Best method (30-map vote_links ensemble) with crawling-duplicate removal.

    The idea's 'consecutive eight-row blocks' cannot be used: the scorer shuffles the
    rows and methods must never use row numbers. The order-free version of the same
    rule: a pair of rows that are each other's nearest neighbour and closer than
    0.5 x the median pairwise Manhattan distance counts as a repeated trial; one row
    of each such pair is dropped before the ensemble is trained, and a dropped row
    takes the group of its nearest kept row.
    """
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n = len(Ztr)
    D = dist(Ztr, Ztr)
    np.fill_diagonal(D, np.inf)
    nn = D.argmin(1)
    mutual = nn[nn] == np.arange(n)
    thr = 0.5 * np.median(D[np.isfinite(D)])
    drop = set()
    for i in np.where(mutual & (D[np.arange(n), nn] < thr))[0]:
        drop.add(max(i, nn[i]))          # keep the lower index of the pair
    keep = np.array([i for i in range(n) if i not in drop])
    gk, gte = vote_links(Ztr[keep], Zte, seed, maps=30, size=8, passes=100)
    gtr = np.empty(n, int)
    gtr[keep] = gk
    if len(drop):
        dk = np.array(sorted(drop))
        gtr[dk] = gk[dist(Ztr[dk], Ztr[keep]).argmin(1)]
    return gtr, gte
