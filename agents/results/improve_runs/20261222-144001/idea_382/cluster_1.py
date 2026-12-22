import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20

        cnt = np.bincount(a, minlength=len(W)).astype(float)
        occ = np.where(cnt >= 2)[0]
        O = np.zeros((n, len(W)))
        O[np.arange(n), a] = 1.0
        M = (O[:, occ] / cnt[occ]) @ O[:, occ].T
        S += 0.5 * M / 20

        Ob = np.zeros((m, len(W)))
        Ob[np.arange(m), b] = 1.0
        T2 = (Ob[:, occ] / cnt[occ]) @ O[:, occ].T
        T += 0.5 * T2 / 20

    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)