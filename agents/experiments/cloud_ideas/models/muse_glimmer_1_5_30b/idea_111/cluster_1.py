import numpy as np
from movement_lab import train_map, links, top_vectors, kmeans, unit_rows, dist, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        two_tr = np.argsort(dist(Ztr, W), axis=1)[:, :2]
        two_te = np.argsort(dist(Zte, W), axis=1)[:, :2]
        a, b = two_tr[:, 0], two_tr[:, 1]
        a_te, b_te = two_te[:, 0], two_te[:, 1]
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        # Runner-up context: best-best, runner-up-runner-up (0.5), and the two
        # best/runner-up crosses (0.25 each, keeping S symmetric).
        S += (Q[np.ix_(a, a)] + 0.5 * Q[np.ix_(b, b)]
               + 0.25 * Q[np.ix_(a, b)] + 0.25 * Q[np.ix_(b, a)]) / maps
        T += (Q[np.ix_(a_te, a)] + 0.5 * Q[np.ix_(b_te, b)]
               + 0.25 * Q[np.ix_(a_te, b)] + 0.25 * Q[np.ix_(b_te, a)]) / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
