import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    mu = Ztr.mean(0)
    sd = Ztr.std(0)
    sd[sd == 0] = 1.0
    lo = mu - 2.0 * sd
    hi = mu + 5.0 * sd
    Ztr = np.clip(Ztr, lo, hi)
    Zte = np.clip(Zte, lo, hi)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)