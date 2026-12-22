import numpy as np
from movement_lab import vote_links, spectral_7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr1, gte1 = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    gtr2, gte2 = spectral_7(Ztr, Zte, seed)
    T = 0.5 * ((gte1[:, None] == gtr1[None, :]) + (gte2[:, None] == gtr2[None, :])).astype(float)
    G = np.zeros((len(gtr1), 7))
    G[np.arange(len(gtr1)), gtr1] = 1
    return gtr1, (T @ G).argmax(1)