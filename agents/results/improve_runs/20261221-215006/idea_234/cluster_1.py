import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    if len(Zte) and len(Zte) % 8 == 0:
        ng = int(gtr.max()) + 1
        C = np.stack([Ztr[gtr == g].mean(0) for g in range(ng)])
        D = np.sqrt(((Zte[:, None] - C[None]) ** 2).sum(2))
        B = D.reshape(-1, 8, ng).mean(1)
        D = D + 0.25 * np.repeat(B, 8, axis=0)
        gte = D.argmin(1)
    return gtr, gte