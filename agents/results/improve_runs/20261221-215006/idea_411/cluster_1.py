import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr = np.asarray(Ztr, dtype=float)
    Zte = np.asarray(Zte, dtype=float)
    m = np.median(Ztr, axis=0)
    q1, q3 = np.percentile(Ztr, [25, 75], axis=0)
    s = (q3 - q1) / 1.349
    sd = Ztr.std(axis=0)
    s = np.where(s > 1e-12, s, sd)
    s = np.where(s > 1e-12, s, 1.0)
    A = np.clip((Ztr - m) / s, -3, 3)
    B = np.clip((Zte - m) / s, -3, 3)
    return vote_links(A, B, seed, maps=30, size=8, passes=100)