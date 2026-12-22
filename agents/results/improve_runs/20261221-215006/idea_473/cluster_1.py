import numpy as np
from movement_lab import vote_links

KW = dict(maps=30, size=8, passes=100)


def _group_means(A, gtr, ng=7):
    G = np.zeros((ng, A.shape[1]))
    for g in range(ng):
        m = gtr == g
        if m.any():
            G[g] = A[m].mean(0)
    return G


def cluster(Ztr, Zte, seed):
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    # first ensemble pass
    gtr1, _ = vote_links(A, B, seed, **KW)
    G = _group_means(A, gtr1)
    # group-refined 28th feature: projection of each row onto its group centroid
    gte0 = ml_dist_argmin(B, G)
    vtr = (A * G[gtr1]).sum(1)
    vte = (B * G[gte0]).sum(1)
    mu, sd = vtr.mean(), vtr.std()
    if sd == 0:
        sd = 1.0
    A2 = np.hstack([A, ((vtr - mu) / sd)[:, None]])
    B2 = np.hstack([B, ((vte - mu) / sd)[:, None]])
    # second ensemble pass on the 28-dim features
    return vote_links(A2, B2, seed, **KW)


def ml_dist_argmin(B, G):
    d = B[:, None, :] - G[None]
    return (d * d).sum(2).argmin(1)