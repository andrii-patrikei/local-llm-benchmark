import numpy as np
from movement_lab import vote_links


def smooth(Z, ref, sigma=0.25):
    out = np.empty_like(Z, dtype=float)
    for c in range(Z.shape[1]):
        d = Z[:, c][:, None] - ref[:, c][None, :]
        W = np.exp(-(d * d) / (2 * sigma * sigma))
        out[:, c] = W @ ref[:, c] / W.sum(axis=1)
    return out


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Ztr = smooth(Ztr, Ztr)
    Zte = smooth(Zte, Ztr)
    return vote_links(Ztr, Zte, seed, maps=30, size=8, passes=100)