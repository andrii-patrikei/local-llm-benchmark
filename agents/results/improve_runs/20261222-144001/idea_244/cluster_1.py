import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    # the idea's selection criterion (within-child vs between-child variance) is degenerate
    # after per-child standardization and child identity is unknown, so the columns are
    # selected by a label-free proxy: highest kurtosis = most asymmetric feature profiles.
    k = ((Ztr - Ztr.mean(0)) ** 4).mean(0) / (Ztr.std(0) ** 4)
    w = np.full(27, 1.2)
    w[np.argsort(-k)[:9]] = 1.5
    return vote_links(Ztr * w, Zte * w, seed, maps=20, size=7, passes=200)