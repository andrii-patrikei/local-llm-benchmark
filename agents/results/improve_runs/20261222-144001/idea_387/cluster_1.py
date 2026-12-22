import numpy as np
from movement_lab import train_map, dist, top_vectors, kmeans, unit_rows, GROUPS


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def ranks(D):
    o = np.argsort(D, axis=1)
    r = np.empty_like(o)
    np.put_along_axis(r, o, np.arange(D.shape[1])[None], 1)
    return r


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        R = ranks(dist(Ztr, W)) + ranks(dist(Ztr, W, False))
        Rt = ranks(dist(Zte, W)) + ranks(dist(Zte, W, False))
        two = np.argsort(R, axis=1)[:, :2]
        a, b = two[:, 0], Rt.argmin(1)
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C = C + C.T
        selfc = np.bincount(a, minlength=len(W))
        L = C / np.sqrt(selfc[:, None] + 1) / np.sqrt(selfc[None, :] + 1)
        C = L + 0.5 * np.eye(len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)