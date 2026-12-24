import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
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
    w, U, d = top_vectors(S, GROUPS)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    dim = Uu.shape[1]
    dists = np.empty((len(V), GROUPS))
    for j in range(GROUPS):
        rows = Uu[lab == j]
        if len(rows) < 2:
            dists[:, j] = ((V - centres[j]) ** 2).sum(1)
            continue
        cov = np.cov(rows, rowvar=False)
        cov = cov + 0.1 * (np.trace(cov) / dim) * np.eye(dim)
        inv = np.linalg.inv(cov)
        diff = V - centres[j]
        dists[:, j] = np.einsum('ij,jk,ik->i', diff, inv, diff)
    return lab, dists.argmin(1)
