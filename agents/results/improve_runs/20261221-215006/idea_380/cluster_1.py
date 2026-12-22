import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    a = np.arange(Ztr.shape[0]) % 2 == 0
    h1, h2 = Ztr[a], Ztr[~a]
    iqr1 = np.percentile(h1, 75, axis=0) - np.percentile(h1, 25, axis=0)
    iqr2 = np.percentile(h2, 75, axis=0) - np.percentile(h2, 25, axis=0)
    avg = 0.5 * (iqr1 + iqr2)
    w = np.clip(np.minimum(iqr1, iqr2) / np.where(avg > 0, avg, 1e-12), 0.5, 1.5)
    return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)