import numpy as np
from movement_lab import train_map, links, kmeans, dist, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    C = np.zeros((n, n))          # averaged co-association (raw)
    T = np.zeros((m, n))          # test-to-train similarity, per-map normalized
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        Q = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        C += Q[np.ix_(a, a)] / maps
        dmap = np.sqrt(np.maximum(Q.sum(1), 1e-12))
        T += (Q / dmap[:, None] / dmap)[np.ix_(b, a)] / maps
    d = np.sqrt(np.maximum(C.sum(1), 1e-12))
    S = C / d[:, None] / d        # symmetric normalization of the averaged C
    w, U = np.linalg.eigh(S)
    U = U[:, -GROUPS:]
    Un = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    lab, centres = kmeans(Un, GROUPS, seed)
    V = T / d @ U
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)