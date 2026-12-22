import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3.5, 2.5), np.clip(Zte, -3.5, 2.5)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)