import numpy as np
from movement_lab import (train_map, links, dist, top_vectors, kmeans,
                          unit_rows, GROUPS)


def _vote(Ztr, Zte, seed, maps=20, size=7, passes=200):
    """Same vote_links as the current best, but it also returns the U-space
    embedding, the k-means centres and the projected test rows, so that a
    refinement pass can be built on top of it."""
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, centres, U, V


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab, centres, U, V = _vote(Ztr, Zte, seed)

    # --- residual-aware row refinement, one pass, lambda = 0.3 -------------
    # Residual of a row: its clipped feature vector minus the mean residual of
    # its group.  Taken from the global mean, the group's mean residual is the
    # group centroid offset, so the second term is the raw-space distance of
    # the row to the centroid of its group (the literal "row minus own group
    # mean" would make every group's mean residual exactly 0 and change nothing).
    mu = Ztr.mean(0)
    M = np.stack([Ztr[lab == g].mean(0) if (lab == g).any() else mu
                  for g in range(GROUPS)])
    dU = ((U[:, None] - centres[None]) ** 2).sum(2)          # U-space, as before
    dR = np.sqrt(((Ztr[:, None, :] - M[None]) ** 2).sum(2))  # raw 27-d residual
    new = (dU / max(dU.mean(), 1e-9)
           + 0.3 * dR / max(dR.mean(), 1e-9)).argmin(1)

    C = np.stack([U[new == g].mean(0) if (new == g).any() else centres[g]
                  for g in range(GROUPS)])
    return new, ((V[:, None] - C[None]) ** 2).sum(2).argmin(1)
