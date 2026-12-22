import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # degree-normalize the averaged co-association matrix (equalise hub rows)
    s = np.maximum(S.sum(1), 1e-12)
    S = S / np.sqrt(s[:, None] * s)
    # keep only the top 20 values per row (sharpen boundaries)
    k = min(20, S.shape[1])
    idx = np.argpartition(S, -k, axis=1)[:, -k:]
    mask = np.zeros_like(S, dtype=bool)
    mask[np.arange(len(S))[:, None], idx] = True
    S = S * mask
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Tn = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None]
    V = unit_rows(Tn / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
