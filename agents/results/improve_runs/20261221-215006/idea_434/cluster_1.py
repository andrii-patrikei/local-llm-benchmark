import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    idx = np.argpartition(D, 19, axis=1)[:, :20]
    d = np.take_along_axis(D, idx, axis=1)
    w = 1.0 / np.maximum(d, 1e-6) ** 2
    votes = np.zeros((len(Zte), 8))
    np.add.at(votes, (np.arange(len(Zte))[:, None], gtr[idx]), w)
    return gtr, votes.argmax(1)