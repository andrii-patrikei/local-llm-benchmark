import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    med = np.median(Ztr, axis=0)
    mad = np.median(np.abs(Ztr - med), axis=0)
    s = 1.4826 * mad
    lo = np.where(s > 1e-9, med - 3.0 * s, Ztr.min(axis=0))
    hi = np.where(s > 1e-9, med + 3.0 * s, Ztr.max(axis=0))
    Ztr, Zte = np.clip(Ztr, lo, hi), np.clip(Zte, lo, hi)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)