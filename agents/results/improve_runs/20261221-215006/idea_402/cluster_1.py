import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    Qs, As, Bs, quals = [], [], [], np.zeros(maps)
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        d = dist(Ztr, W)
        a = d.argmin(1)
        Bs.append(dist(Zte, W).argmin(1)); As.append(a)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Qs.append(C / dd[:, None] / dd)
        quals[i] = d.min(1).mean()
    w = np.exp(-(quals - quals.min()) / max(quals.std(), 1e-12))
    w /= w.sum()
    S = sum(wi * Q[np.ix_(ai, ai)] for wi, Q, ai in zip(w, Qs, As))
    T = sum(wi * Q[np.ix_(bi, ai)] for wi, Q, ai, bi in zip(w, Qs, As, Bs))
    wv, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / wv)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)