import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def whiten(A, B, eps_frac=0.01):
    C = np.cov(A.T)
    w, V = np.linalg.eigh(C)
    eps = eps_frac * w.max()
    M = V @ np.diag(1.0 / np.sqrt(w + eps)) @ V.T
    return A @ M, B @ M


def local_scale(A, B, k=5):
    """rho_i = mean Euclidean distance of row i to its k nearest training rows.
    Training rows scaled by their own rho, test rows by the mean distance to their
    k nearest training rows."""
    D = np.sqrt(((A[:, None] - A[None]) ** 2).sum(2))
    np.fill_diagonal(D, np.inf)
    rho = np.partition(D, k - 1, axis=1)[:, :k].mean(1)
    DT = np.sqrt(((B[:, None] - A[None]) ** 2).sum(2))
    rhoT = np.partition(DT, k - 1, axis=1)[:, :k].mean(1)
    return A / rho[:, None], B / rhoT[:, None]


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    Ztr, Zte = whiten(Ztr, Zte)
    Ztr, Zte = local_scale(Ztr, Zte)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        L = links(Ztr, W)
        selfc = np.bincount(a, minlength=len(W))
        L = L / np.sqrt(selfc[:, None] + 1) / np.sqrt(selfc[None, :] + 1)
        C = L + 0.5 * np.eye(len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(b, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)