import numpy as np
from movement_lab import train_map, links, dist, vote_links


def _coassoc(Z, seed, maps, size, passes):
    """Co-association of all rows of Z: short robust maps vote on same-node-or-linked-node."""
    n = len(Z)
    C = np.zeros((n, n))
    for i in range(maps):
        W = train_map(Z, 1000 * seed + i, size, passes=passes)
        a = dist(Z, W).argmin(1)
        Cm = links(Z, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(Cm.sum(1), 1e-12))
        C += (Cm / d[:, None] / d)[np.ix_(a, a)] / maps
    return C


def cluster(Ztr, Zte, seed):
    A, B = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    gtr, _ = vote_links(A, B, seed, maps=30, size=8, passes=100)
    # one joint vote_links-style co-association over training+test rows
    C = _coassoc(np.vstack([A, B]), seed, maps=30, size=8, passes=100)
    gs = sorted(set(gtr.tolist()))
    sim = C[len(A):, :len(A)]          # test rows x training rows (own row excluded)
    gte = np.array([gs[int(np.argmax([sim[j][gtr == g].mean() for g in gs]))]
                    for j in range(len(B))])
    return gtr, gte