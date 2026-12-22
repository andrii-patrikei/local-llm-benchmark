import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    m = np.median(Ztr, axis=0)
    q75, q25 = np.percentile(Ztr, [75, 25], axis=0)
    s = np.maximum((q75 - q25) / 1.349, 1e-6)
    Ztr = np.clip((Ztr - m) / s, -3, 3)
    Zte = np.clip((Zte - m) / s, -3, 3)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)