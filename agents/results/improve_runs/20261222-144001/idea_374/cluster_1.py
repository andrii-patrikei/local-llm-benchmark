import numpy as np
from movement_lab import vote_links


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)