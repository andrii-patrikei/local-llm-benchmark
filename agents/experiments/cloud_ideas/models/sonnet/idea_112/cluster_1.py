import numpy as np
from movement_lab import dist, train_map, links, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    n, maps = len(Ztr), 20
    S, T = np.zeros((n, n)), np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    D = dist(Ztr, Ztr)
    np.fill_diagonal(D, np.inf)

    def neighbours(D):
        N = np.zeros(D.shape)
        np.put_along_axis(N, np.argsort(D, axis=1, kind="stable")[:, :20], 1.0, axis=1)
        return N

    N, Nt = neighbours(D), neighbours(dist(Zte, Ztr))
    P, Pt = N @ N.T / 20, Nt @ N.T / 20
    ms, mp = S.mean(), P.mean()
    S, T = S / ms + P / mp, T / ms + Pt / mp
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    R = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((R[:, None] - centres[None]) ** 2).sum(2).argmin(1)
