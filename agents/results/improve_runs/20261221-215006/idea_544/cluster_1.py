import math
import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS
from best import _qnorm


def _binarize(S):
    med = np.median(S[S > 0])
    B = (S > med).astype(float)
    return 0.5 * (B + B.T)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = _qnorm(Ztr, Zte, 2.5)
    N, T = len(Ztr), len(Zte)
    S = np.zeros((N, N))
    Tm = np.zeros((T, N))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        Tm += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(_binarize(S), GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(Tm / np.sqrt(np.maximum(Tm.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)