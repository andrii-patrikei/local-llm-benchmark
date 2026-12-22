import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    # Reliability-weighted feature distances: suppress columns whose robust
    # spread is small relative to the typical column (heavy-tailed columns
    # keep a full standard deviation from a few extreme values but little
    # reproducible variation), so they cannot dominate Manhattan winners.
    mad = np.median(np.abs(Ztr - np.median(Ztr, axis=0)), axis=0)
    m = np.median(mad)
    w = np.minimum(1.0, mad / m) if m > 0 else np.ones(Ztr.shape[1])
    return vote_links(Ztr * w, Zte * w, seed, maps=30, size=8, passes=100)