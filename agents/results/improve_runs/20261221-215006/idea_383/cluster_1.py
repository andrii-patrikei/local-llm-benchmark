import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    D = np.abs(Zte[:, None, :] - Ztr[None, :, :]).sum(axis=2)
    idx = np.argpartition(D, 12, axis=1)[:, :12]
    groups = np.zeros(len(Zte), dtype=int)
    for i in range(len(Zte)):
        vals, cnts = np.unique(gtr[idx[i]], return_counts=True)
        groups[i] = vals[np.argmax(cnts)]
    return gtr, groups