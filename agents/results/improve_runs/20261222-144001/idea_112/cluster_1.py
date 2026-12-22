import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    col_sd = Ztr.std(0, ddof=1)          # across-child sd of each feature
    Ztr = Ztr / (col_sd + 1e-9)          # equalise the features
    Zte = Zte / (col_sd + 1e-9)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)