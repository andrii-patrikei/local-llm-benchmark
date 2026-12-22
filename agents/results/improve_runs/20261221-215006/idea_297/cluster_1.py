import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    lab, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(2)
    idx = np.argpartition(D, 15, axis=1)[:, :15]
    votes = np.zeros((len(Zte), int(lab.max()) + 2))
    np.add.at(votes, (np.repeat(np.arange(len(Zte)), 15), lab[idx].ravel()), 1)
    return lab, votes.argmax(1)