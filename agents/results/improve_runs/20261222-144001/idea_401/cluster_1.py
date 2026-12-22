import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def rank_rows(L):
    n = L.shape[0]
    rk = np.empty((n, n))
    for i in range(n):
        order = np.argsort(L[i], kind='stable')
        ranks = np.arange(n, dtype=float)
        vals = L[i][order]
        j = 0
        while j < n:
            k = j
            while k + 1 < n and vals[k + 1] == vals[j]:
                k += 1
            if k > j:
                ranks[j:k + 1] = ranks[j:k + 1].mean()
            j = k + 1
        rk[i][order] = ranks
    return rk


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W)
        selfc = np.bincount(a, minlength=len(W))
        L = L / np.sqrt(selfc[:, None] + 1) / np.sqrt(selfc[None, :] + 1)
        rk = rank_rows(L)
        C = (rk + rk.T) / 2
        C = C + 0.5 * np.eye(len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)