import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    s = np.std(Ztr, axis=0)
    w = np.clip(s / np.median(s), 0.8, 1.25)
    return vote_links(Ztr * w, Zte * w, seed, maps=20, size=7, passes=200)
