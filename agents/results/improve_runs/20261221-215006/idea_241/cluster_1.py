import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    lo = np.quantile(Ztr, 0.02, axis=0)
    hi = np.quantile(Ztr, 0.98, axis=0)
    Ztr = np.clip(Ztr, lo, hi)
    Zte = np.clip(Zte, lo, hi)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)