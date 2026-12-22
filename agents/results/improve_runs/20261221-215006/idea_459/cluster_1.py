import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    med = np.median(Ztr, axis=0)
    mad = 1.4826 * np.median(np.abs(Ztr - med), axis=0)
    mad[mad < 1e-9] = 1.0
    lo, hi = med - 3.0 * mad, med + 3.0 * mad
    Ztr, Zte = np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)