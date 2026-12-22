import numpy as np
from movement_lab import vote_links, pam


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, d = Ztr.shape
    nr = 5
    Ctr = np.zeros((n, n))          # co-association of training rows over the 5 runs
    R = np.zeros((n, len(Zte)))     # cross co-association: train row x test row
    for j in range(nr):
        cols = np.arange(j, d, nr)  # deterministic balanced folds: 6,6,5,5,5 columns
        lab, lte = vote_links(Ztr[:, cols], Zte[:, cols], seed, maps=12, size=8, passes=100)
        Ctr += (lab[:, None] == lab[None, :])
        R += (lab[:, None] == lte[None, :])
    Ctr /= nr
    R /= nr
    lab_tr = pam(1.0 - Ctr, 7)      # pam on the transformed similarity (distance)
    G = np.zeros((7, len(Zte)))     # per-row test assignment: mean cross co-association
    for g in range(7):              # of the cluster's training rows; no test-test dependence
        sel = lab_tr == g
        if sel.any():
            G[g] = R[sel].sum(0) / sel.sum()
    return lab_tr, G.argmax(0)