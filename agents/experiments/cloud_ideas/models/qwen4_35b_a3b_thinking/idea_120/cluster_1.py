import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    """vote_links with common-neighbor support: downweight bridge edges in S."""
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    S = 0.5 * (S + S.T)
    N = np.zeros_like(S, bool)
    for i in range(len(S)):
        row = S[i].copy()
        row[i] = -np.inf
        idx = np.argsort(row)[::-1][:6]
        N[i, idx[row[idx] > 0]] = True
    deg = N.sum(1)
    M = (N.astype(float) @ N.astype(float).T) / (np.minimum(deg[:, None], deg[None, :]) + 1e-9)
    np.fill_diagonal(M, 1.0)
    S = S * (0.5 + M)
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)