import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    C = np.corrcoef(Ztr, rowvar=False)
    C = np.nan_to_num(C)
    keep = np.ones(Ztr.shape[1], dtype=bool)
    for j in range(Ztr.shape[1]):
        for i in range(j):
            if keep[i] and abs(C[i, j]) > 0.9:
                keep[j] = False
                break
    Ztr, Zte = Ztr[:, keep], Zte[:, keep]
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
