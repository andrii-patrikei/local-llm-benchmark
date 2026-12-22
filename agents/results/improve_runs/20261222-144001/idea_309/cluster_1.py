import numpy as np
from movement_lab import train_map, links, top_vectors, unit_rows, kmeans, dist


def _vote_matrices(Ztr, Zte, seed, maps=20, size=7, passes=200):
    """Same voting matrices as movement_lab.vote_links, but with a chosen node map."""
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    return S, T


def _silhouette(U, lab):
    """Mean silhouette of a labelling of the rows of U (Euclidean)."""
    D = np.sqrt(np.maximum(((U[:, None] - U[None]) ** 2).sum(2), 0))
    s = np.zeros(len(U))
    labs = np.unique(lab)
    for j in labs:
        m = lab == j
        if m.sum() <= 1:
            continue
        a = D[np.ix_(m, m)].sum(1) / (m.sum() - 1)
        b = np.full(int(m.sum()), np.inf)
        for j2 in labs:
            if j2 == j:
                continue
            b = np.minimum(b, D[np.ix_(m, lab == j2)].mean(1))
        s[m] = (b - a) / np.maximum(a, b)
    return s.mean()


def _vote_full(Ztr, Zte, seed, k, maps=20, size=7, passes=200):
    """vote_links with the spectral cut and k-means forced to k groups."""
    S, T = _vote_matrices(Ztr, Zte, seed, maps, size, passes)
    w, U, d = top_vectors(S, k)
    lab, centres = kmeans(unit_rows(U), k, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    # stability selection: 10 runs of 70% subsamples, silhouette for k = 2..7
    rng = np.random.default_rng(seed * 7919 + 13)
    n = len(Ztr)
    A = np.zeros(8)
    for r in range(10):
        idx = rng.choice(n, int(0.7 * n), replace=False)
        S, _ = _vote_matrices(Ztr[idx], Ztr[idx], seed * 100 + r, 20, 7, 200)
        U = unit_rows(top_vectors(S, 7)[1])
        for k in range(2, 8):
            lab, _ = kmeans(U, k, seed * 1000 + r, starts=10)
            A[k] += _silhouette(U, lab)
    kstar = int(np.argmax(A[2:])) + 2
    return _vote_full(Ztr, Zte, seed, kstar)