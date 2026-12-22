import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def _avg_ranks(v):
    """Average rank of each value (ties share the mean rank)."""
    o = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[o] = np.arange(len(v))
    sv = v[o]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        n = len(W)
        C = links(Ztr, W)
        occ = np.bincount(a, minlength=n).astype(float)
        occ_rank = np.argsort(np.argsort(occ, kind="stable"), kind="stable") / (n - 1)
        vals = C.ravel()
        idx = np.flatnonzero(vals)
        cnt = len(idx)
        M = np.zeros((n, n))
        if cnt > 1:
            M.flat[idx] = _avg_ranks(vals[idx]) / (cnt - 1)
        d = np.arange(n)
        M[d, d] += occ_rank                      # occupancy only on the diagonal
        M /= np.maximum(M.sum(1, keepdims=True), 1e-12)
        S += M[np.ix_(a, a)] / 20
        T += M[np.ix_(b, a)] / 20
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)