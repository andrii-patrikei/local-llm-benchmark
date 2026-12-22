import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    lo = np.quantile(Ztr, 0.05, axis=0)
    hi = np.quantile(Ztr, 0.95, axis=0)
    Ztr, Zte = np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)