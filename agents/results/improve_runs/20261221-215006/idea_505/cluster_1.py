import numpy as np
from movement_lab import train_map, dist, links, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)

    # co-association matrix from short robust maps (as in vote_links)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    # adaptive-k mutual-union sparsification of C
    k = max(5, int(0.02 * n))
    top = np.argsort(-S, axis=1)[:, :k]
    A = np.zeros((n, n))
    rows = np.repeat(np.arange(n), k)
    cols = top.ravel()
    A[rows, cols] = S[rows, cols]
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)

    # normalized Laplacian eigenmap, skipping the trivial eigenvector
    dA = np.maximum(A.sum(1), 1e-9)
    An = A / np.sqrt(dA)[:, None] / np.sqrt(dA)[None, :]
    w, v = np.linalg.eigh(An)
    nu = w[-8:-1]
    U = v[:, -8:-1]
    nu = np.where(np.abs(nu) < 1e-8, 1e-8, nu)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)

    # Nyström extension of the test rows onto the eigenvector space
    dt = np.maximum(T.sum(1), 1e-12)
    V = (T / np.sqrt(dt)[:, None]) @ (U / np.sqrt(dA)[:, None]) / nu[None, :]
    gte = ((unit_rows(V)[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return lab, gte