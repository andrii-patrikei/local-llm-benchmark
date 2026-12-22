import numpy as np
from movement_lab import vote_links


def _weights(Z, gtr, power):
    w = np.zeros(Z.shape[1])
    for j in range(Z.shape[1]):
        x = Z[:, j]
        overall = x.mean()
        between = 0.0
        within = 0.0
        for g in np.unique(gtr):
            xg = x[gtr == g]
            if len(xg) == 0:
                continue
            between += len(xg) * (xg.mean() - overall) ** 2
            within += ((xg - xg.mean()) ** 2).sum()
        w[j] = between / (within / len(x) + 1e-6)
    w = w ** power
    return w / w.sum()


def cluster(Ztr, Zte, seed):
    Ztr = np.clip(Ztr, -3, 3)
    Zte = np.clip(Zte, -3, 3)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)
    w = _weights(Ztr, gtr, 0.5)
    return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)