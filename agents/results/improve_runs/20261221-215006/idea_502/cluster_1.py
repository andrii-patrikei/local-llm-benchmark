import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    # per-group per-feature IQR, median across groups
    iqs = []
    for g in np.unique(gtr):
        m = gtr == g
        if m.sum() >= 2:
            iqs.append(np.subtract(*np.percentile(Ztr[m], [75, 25], axis=0)))
    if not iqs:
        return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    med_iqr = np.median(np.array(iqs), axis=0)
    med = np.median(Ztr, axis=0)
    lo, hi = med - 2 * med_iqr, med + 2 * med_iqr
    Ztr2 = np.clip(Ztr, lo, hi)
    Zte2 = np.clip(Zte, lo, hi)
    return vote_links(Ztr2, Zte2, seed, maps=30, size=8, passes=100)