import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    # group-size-adjusted nearest-neighbour placement of the test rows
    D = dist(Zte, Ztr, manhattan=True)
    k = min(15, len(Ztr))
    idx = np.argpartition(D, k - 1, axis=1)[:, :k]
    ng = gtr[idx]
    G = 7
    cnt = np.stack([(ng == g).sum(1) for g in range(G)], axis=1)
    prev = np.bincount(gtr, minlength=G).astype(float)
    prev[prev == 0] = 1.0
    return gtr, (cnt / prev).argmax(1)