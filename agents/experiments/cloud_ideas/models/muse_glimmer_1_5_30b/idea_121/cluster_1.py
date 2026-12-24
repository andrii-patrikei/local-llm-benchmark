import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    C = np.nan_to_num(np.corrcoef(Ztr, rowvar=False))
    keep = []
    for j in range(Ztr.shape[1]):
        if all(abs(C[j, k]) < 0.85 for k in keep):
            keep.append(j)
    return vote_links(Ztr[:, keep], Zte[:, keep], seed, maps=20, size=7, passes=200)
