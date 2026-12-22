import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    m = Ztr.mean(0)
    s = Ztr.std(0)
    s = np.where(s > 1e-12, s, 1.0)
    Ztr = (Ztr - m) / s
    Zte = (Zte - m) / s
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)