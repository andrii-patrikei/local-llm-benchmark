import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    A = Ztr - Ztr.mean(0)
    cov = A.T @ A / len(Ztr)
    w, V = np.linalg.eigh(cov)
    v = V[:, -1]                      # common direction of the training rows
    Ztr = Ztr - 0.5 * np.outer(Ztr @ v, v)
    Zte = Zte - 0.5 * np.outer(Zte @ v, v)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
