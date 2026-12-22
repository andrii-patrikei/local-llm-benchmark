import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    mu = Ztr.mean(0)
    U, S, Vt = np.linalg.svd(Ztr - mu, full_matrices=False)
    V = Vt[:12].T
    Ztr, Zte = (Ztr - mu) @ V, (Zte - mu) @ V
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)