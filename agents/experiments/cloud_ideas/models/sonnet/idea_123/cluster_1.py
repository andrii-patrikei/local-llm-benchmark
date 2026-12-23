import numpy as np
from movement_lab import vote_links, dist


def gains(Z):
    n, F = Z.shape
    D = dist(Z, Z)
    m = np.zeros(F)
    for j in range(F):
        Dj = D - np.abs(Z[:, j][:, None] - Z[:, j][None])
        np.fill_diagonal(Dj, np.inf)
        nb = np.argsort(Dj, axis=1, kind="stable")[:, :5]
        m[j] = ((Z[:, j][:, None] - Z[:, j][nb]) ** 2).mean() / max(Z[:, j].var(), 1e-12)
    return np.clip(np.sqrt(np.median(m) / np.maximum(m, 1e-12)), 0.5, 2.0)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    g = gains(Ztr)
    return vote_links(Ztr * g, Zte * g, seed, maps=20, size=7, passes=200)
