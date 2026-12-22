import numpy as np
from movement_lab import vote_links


def _ranks(Ztr, Zte):
    n = Ztr.shape[0]
    p = Ztr.shape[1]
    A = np.empty((n, p))
    B = np.empty((Zte.shape[0], p))
    for j in range(p):
        col = np.sort(Ztr[:, j])
        lo = np.searchsorted(col, Ztr[:, j], "left")
        hi = np.searchsorted(col, Ztr[:, j], "right")
        A[:, j] = (lo + hi) * 0.5 / (n - 1)
        lo = np.searchsorted(col, Zte[:, j], "left")
        hi = np.searchsorted(col, Zte[:, j], "right")
        B[:, j] = (lo + hi) * 0.5 / (n - 1)
    return A, B


def cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -3, 3)
    Zte = np.clip(Zte, -3, 3)
    A, B = _ranks(Ztr, Zte)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)
