import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    lab, _ = vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
    A = np.c_[Ztr, np.ones(len(Ztr))]
    B = np.c_[Zte, np.ones(len(Zte))]
    P = 10.0 * np.eye(A.shape[1])
    P[-1, -1] = 0
    H = np.linalg.solve(A.T @ A + P, A.T)
    for _ in range(10):
        M = H @ np.eye(7)[lab]
        lab = (A @ M).argmax(1)
    return lab, (B @ M).argmax(1)
