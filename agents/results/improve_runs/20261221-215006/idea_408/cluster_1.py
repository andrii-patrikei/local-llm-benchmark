import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    # distance-weighted nearest-neighbour placement of the test rows
    k, eps = 15, 1.0
    D = dist(Zte, Ztr, manhattan=True)
    idx = np.argsort(D, axis=1)[:, :k]
    w = 1.0 / (D[np.arange(len(D))[:, None], idx] + eps)
    gte = np.empty(len(Zte), int)
    for i in range(len(Zte)):
        gte[i] = np.bincount(gtr[idx[i]], weights=w[i], minlength=8).argmax()
    return gtr, gte