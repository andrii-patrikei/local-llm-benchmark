import numpy as np
from movement_lab import train_map, dist, links, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    """30-map ensemble, but the co-association matrix is averaged raw and
    symmetrically normalized once (D^-1/2 C D^-1/2) before the spectral reading."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        S += C[np.ix_(a, a)]
        T += C[np.ix_(b, a)]
    S /= maps
    T /= maps
    ds = np.sqrt(np.maximum(S.sum(1), 1e-12))
    M = S / ds[:, None] / ds
    w, U = np.linalg.eigh(M)
    w, U = w[-GROUPS:], U[:, -GROUPS:]
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    dt = np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    V = unit_rows(T / dt / ds @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
