import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, p = len(Ztr), len(Zte)
    Ls, As, Bs = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        Ls.append(links(Ztr, W))
        As.append(a)
        Bs.append(b)
    C = np.sum(Ls, axis=0)
    iu = np.tril_indices(size * size, -1)
    Cv = C[iu]
    Cc = Cv - Cv.mean()
    Cd = np.sqrt((Cc * Cc).sum())
    w = np.zeros(maps)
    for i in range(maps):
        v = Ls[i][iu]
        vc = v - v.mean()
        den = np.sqrt((vc * vc).sum()) * Cd
        w[i] = (vc * Cc).sum() / den if den > 0 else 0.0
    w = np.maximum(w, 0.0)
    w /= w.sum() if w.sum() > 0 else 1.0
    S = np.zeros((n, n))
    T = np.zeros((p, n))
    for i in range(maps):
        a = As[i]
        m = Ls[i].shape[0]
        Ci = Ls[i] + np.diag(2.0 * np.bincount(a, minlength=m))
        d = np.sqrt(np.maximum(Ci.sum(1), 1))
        Q = Ci / d[:, None] / d
        S += w[i] * Q[np.ix_(a, a)]
        T += w[i] * Q[np.ix_(Bs[i], a)]
    ew, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / ew)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)