import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    # principal directions from the training rows only
    mu = Ztr.mean(0)
    C = np.cov((Ztr - mu).T)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    share = np.cumsum(vals) / vals.sum()
    m = int(np.searchsorted(share, 0.95) + 1)
    P = vecs[:, :m]
    Ptr, Pte = (Ztr - mu) @ P, (Zte - mu) @ P
    Ptr, Pte = np.clip(Ptr, -2, 2), np.clip(Pte, -2, 2)
    return vote_links(Ptr, Pte, seed, maps=20, size=7, passes=200)
