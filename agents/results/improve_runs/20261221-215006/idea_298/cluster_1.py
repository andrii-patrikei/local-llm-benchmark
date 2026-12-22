import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows


def _silhouette(D, lab):
    n = len(D)
    k = int(lab.max()) + 1
    cnt = np.bincount(lab, minlength=k)
    M = np.empty((n, k))
    for j in range(k):
        m = lab == j
        M[:, j] = D[:, m].sum(1) / max(cnt[j], 1)
    a = M[np.arange(n), lab]
    Mo = M.copy()
    Mo[np.arange(n), lab] = np.inf
    b = Mo.min(1)
    s = (b - a) / np.maximum(a, b)
    s[cnt[lab] == 1] = 0.0
    return float(np.nanmean(s))


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    n, m = len(Ztr), len(Zte)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, 7)
    D = 1.0 - S / max(S.max(), 1e-12)
    np.fill_diagonal(D, 0.0)
    best = None
    for k in (5, 6, 7):
        Uk, wk = U[:, -k:], w[-k:]
        lab, centres = kmeans(unit_rows(Uk), k, seed)
        sil = _silhouette(D, lab)
        if best is None or sil > best[0]:
            V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ Uk / wk)
            labte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
            best = (sil, lab, labte)
    return best[1], best[2]