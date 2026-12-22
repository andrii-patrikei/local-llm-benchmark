import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    k = 10
    idx = np.argsort(dist(Zte, Ztr), axis=1)[:, :k]
    w = 1.0 / np.arange(1, k + 1) ** 2
    votes = np.zeros((len(Zte), gtr.max() + 1))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), k), gtr[idx].ravel()), np.tile(w, len(Zte)))
    return gtr, votes.argmax(1)