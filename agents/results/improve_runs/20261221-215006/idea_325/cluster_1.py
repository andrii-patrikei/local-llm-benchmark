import numpy as np
from movement_lab import vote_links


def _ranks(Ztr, Zte):
    """Rank of every value among the TRAINING values (average ranks, 0..1).
    Test rows are mapped with the training empirical CDF, so a test row's group
    never depends on the other test rows."""
    n, p = Ztr.shape
    A = np.empty((n, p)), B = np.empty((len(Zte), p))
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
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    A, B = _ranks(Ztr, Zte)          # Manhattan distance now works on ranks
    return vote_links(A, B, seed, maps=30, size=8, passes=100)
