import numpy as np
from movement_lab import vote_links


def _etasq(Z, lab):
    mu = Z.mean(0)
    tot = ((Z - mu) ** 2).sum(0) / len(Z)
    gm = np.array([Z[lab == g].mean(0) if (lab == g).any() else mu for g in range(7)])
    w = np.array([(lab == g).sum() for g in range(7)]) / len(Z)
    return (w[:, None] * (gm - mu) ** 2).sum(0) / np.maximum(tot, 1e-12)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab1, _ = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
    e = _etasq(Ztr, lab1)
    k = min(9, int((e < 0.5).sum()))
    if k == 0:
        return lab1, _
    keep = np.argsort(e)[k:]
    return vote_links(Ztr[:, keep], Zte[:, keep], seed, maps=20, size=7, passes=200)