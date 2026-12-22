import numpy as np
from movement_lab import dist, vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    idx = np.argpartition(D, 29, axis=1)[:, :30]
    votes = np.apply_along_axis(lambda v: np.bincount(gtr[v], minlength=8), 1, idx)
    gte = votes.argmax(1)
    return gtr, gte