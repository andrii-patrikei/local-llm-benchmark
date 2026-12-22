import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr = np.asarray(Ztr, float)
    Zte = np.asarray(Zte, float)
    lo = np.quantile(Ztr, 0.05, axis=0)
    hi = np.quantile(Ztr, 0.95, axis=0)
    A = np.clip(Ztr, lo, hi)
    mu, sd = A.mean(0), A.std(0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1
    Ztr, Zte = np.clip((Ztr - mu) / sd, -2, 2), np.clip((Zte - mu) / sd, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)