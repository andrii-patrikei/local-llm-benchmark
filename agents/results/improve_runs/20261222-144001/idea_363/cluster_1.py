import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    gtr, gte = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
    groups = np.unique(gtr)
    if len(groups) < 2:
        return gtr, gte
    # training-group centroids in feature space
    C = np.stack([Ztr[gtr == g].mean(0) for g in groups])
    # ambiguity: ratio of 2nd-nearest to nearest centroid distance (Manhattan)
    D = np.abs(Zte[:, None, :] - C[None, :]).sum(2)
    s = np.sort(D, axis=1)
    ratio = s[:, 1] / np.maximum(s[:, 0], 1e-9)
    # eta-squared per feature from the training groups
    mu = Ztr.mean(0)
    SST = ((Ztr - mu) ** 2).sum(0)
    SSB = np.zeros(Ztr.shape[1])
    for g in groups:
        m = gtr == g
        SSB += m.sum() * (Ztr[m].mean(0) - mu) ** 2
    w = SSB / np.maximum(SST, 1e-9)
    # refine only the most ambiguous 15% of test rows
    k = max(1, int(round(0.15 * len(Zte))))
    amb = np.argsort(-ratio, kind="stable")[:k]
    Dw = (np.abs(Zte[amb, None, :] - C[None, :]) * w).sum(2)
    gte = gte.copy()
    gte[amb] = groups[Dw.argmin(1)]
    return gtr, gte