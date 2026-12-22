import numpy as np
from movement_lab import dist, vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = dist(Zte, Ztr, manhattan=True)
    k = 25
    idx = np.argsort(D, axis=1)[:, :k]
    dd = np.take_along_axis(D, idx, 1)
    w = 1.0 / (dd + 0.01)
    votes = np.zeros((len(Zte), int(gtr.max()) + 1))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), k), gtr[idx].ravel()), w.ravel())
    return gtr, votes.argmax(1)