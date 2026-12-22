import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, GROUPS


def wvote2(Ztr, Zte, seed, maps=30, size=8, passes=100):
    """30-map vote as in vote_links, but each best/second-best link count is replaced
    by the confidence weight exp(-(D_second - D_best))."""
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        D = dist(Ztr, W)
        a = D.argmin(1)
        two = np.argsort(D, axis=1)[:, :2]
        D1 = D[np.arange(len(Ztr)), two[:, 0]]
        D2 = D[np.arange(len(Ztr)), two[:, 1]]
        w = np.exp(-(D2 - D1))
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), w)
        C += C.T
        C += np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        b = dist(Zte, W).argmin(1)
        T += Q[np.ix_(b, a)] / maps
    w2, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w2)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    return wvote2(Ztr, Zte, seed)
