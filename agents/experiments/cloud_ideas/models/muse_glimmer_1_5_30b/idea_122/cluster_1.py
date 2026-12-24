import numpy as np
from movement_lab import vote_links


def cluster(Ztr, Zte, seed):
    mu = Ztr.mean(0)
    c = Ztr - mu
    var = (c ** 2).mean(0)
    kurt = (c ** 4).mean(0) / np.maximum(var ** 2, 1e-12) - 3.0
    w = np.clip(1 + 0.35 * np.maximum(kurt, 0) - 0.15 * np.maximum(-kurt, 0), 0.7, 1.4)
    Ztr, Zte = np.clip(Ztr * w, -2, 2), np.clip(Zte * w, -2, 2)
    return vote_links(Ztr, Zte, seed, maps=20, size=7, passes=200)
