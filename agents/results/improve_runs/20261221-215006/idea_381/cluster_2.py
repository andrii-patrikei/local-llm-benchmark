import itertools

import numpy as np

from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans


def average_linkage(D, k):
    """UPGMA agglomeration on a distance matrix, stopping at k groups."""
    D = np.array(D, float)
    np.fill_diagonal(D, 0.0)
    D = np.maximum(D, D.T)
    n = len(D)
    lab = np.arange(n)
    alive = np.ones(n, bool)
    while alive.sum() > k:
        M = np.where(alive[:, None] & alive[None, :], D, np.inf)
        np.fill_diagonal(M, np.inf)
        i, j = np.unravel_index(np.argmin(M), M.shape)
        ni, nj = int((lab == i).sum()), int((lab == j).sum())
        new = (ni * D[i] + nj * D[j]) / (ni + nj)
        D[i] = new
        D[:, i] = new
        D[i, i] = 0.0
        lab[lab == j] = i
        alive[j] = False
    uniq = {v: t for t, v in enumerate(np.unique(lab))}
    return np.array([uniq[v] for v in lab])


def ensemble(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """The vote_links ensemble: averaged normalized node-link similarity S of training rows
    and T of test rows against training rows."""
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1.0))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = ensemble(Ztr, Zte, seed)
    lab = average_linkage(1.0 - S, 7)                  # agglomerative reading of the links
    w, U, dd = top_vectors(S, 7)
    slab, centres = kmeans(unit_rows(U), 7, seed)      # vote_links spectral embedding
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    tlab = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    O = np.zeros((7, 7))
    for j in range(7):
        for g in range(7):
            O[j, g] = int(((slab == j) & (lab == g)).sum())
    perms = np.array(list(itertools.permutations(range(7))))
    tot = O[np.arange(7)[None, :], perms].sum(1)       # sum_j O[j, p[j]]: lab vs p(slab)
    best = perms[tot.argmax()]
    return lab, best[tlab]