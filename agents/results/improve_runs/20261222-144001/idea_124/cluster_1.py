import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    n, m = len(Ztr), len(Zte)
    Ws, As, Bs, Cs = [], [], [], []
    L = None
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W)
        L = C if L is None else L + C
        Ws.append(W); As.append(a); Bs.append(b); Cs.append(C)
    off = np.triu_indices(L.shape[0], 1)
    nz = L[off][L[off] > 0]
    med = float(np.median(nz)) if len(nz) else 0.0
    boost = (L > 0) & (L < med) & ~np.eye(L.shape[0], dtype=bool)
    S = np.zeros((n, n)); T = np.zeros((m, n))
    for i in range(maps):
        Cb = Cs[i] * np.where(boost[i], 3.0, 1.0)
        Cb = Cb + np.diag(2.0 * np.bincount(As[i], minlength=Cb.shape[0]))
        d = np.sqrt(np.maximum(Cb.sum(1), 1))
        Q = Cb / d[:, None] / d
        S += Q[np.ix_(As[i], As[i])] / maps
        T += Q[np.ix_(Bs[i], As[i])] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)