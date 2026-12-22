import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def vote_links_manhattan(Ztr, Zte, seed, maps=20, size=7, passes=200):
    """Same as movement_lab.vote_links, but the test rows are placed by Manhattan
    distance to the training-group centres, matching the Manhattan geometry used to
    train the maps and build the link matrices."""
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gte = np.abs(V[:, None] - centres[None]).sum(2).argmin(1)   # Manhattan placement
    return lab, gte


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    return vote_links_manhattan(Ztr, Zte, seed, maps=20, size=7, passes=200)