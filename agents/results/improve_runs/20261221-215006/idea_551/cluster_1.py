import numpy as np
from movement_lab import vote_links


def _rank_transform(Ztr, Zte):
    N, d = Ztr.shape
    Rtr = np.empty((N, d))
    Rte = np.empty((len(Zte), d))
    for j in range(d):
        col = Ztr[:, j]
        order = np.argsort(col, kind="stable")
        r = np.empty(N)
        r[order] = np.arange(N)
        Rtr[:, j] = r / N - 0.5
        pos = np.clip(np.searchsorted(col[order], Zte[:, j]), 0, N - 1)
        Rte[:, j] = pos / N - 0.5
    return Rtr, Rte


def cluster(Ztr, Zte, seed):
    Rtr, Rte = _rank_transform(Ztr, Zte)
    return vote_links(Rtr, Rte, seed, maps=30, size=8, passes=100)