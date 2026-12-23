import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    D = dist(Ztr, Ztr)
    np.fill_diagonal(D, np.inf)
    nb = np.argsort(D, axis=1, kind="stable")[:, :10]
    A = 0.5 * Ztr + 0.5 * Ztr[nb].mean(1)
    nt = np.argsort(dist(Zte, Ztr), axis=1, kind="stable")[:, :10]
    B = 0.5 * Zte + 0.5 * Ztr[nt].mean(1)
    return vote_links(A, B, seed, maps=20, size=7, passes=200)
