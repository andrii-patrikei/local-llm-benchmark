import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab, gte = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
    Mtr = np.array([np.median(Ztr[lab == g], axis=0) if (lab == g).any() else np.median(Ztr, axis=0)
                    for g in range(7)])
    C = np.abs(Zte[:, None, :] - Mtr[None]).sum(2)
    best = C.argmin(1)
    cmin = C[np.arange(len(Zte)), best]
    c0 = C[np.arange(len(Zte)), gte]
    new = np.where(c0 > 1.35 * cmin, best, gte)
    return lab, new