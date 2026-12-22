import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    n, m = len(Ztr), len(Zte)
    Qs, Ts, scores = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        counts = np.bincount(a, minlength=len(W))
        C = links(Ztr, W) + np.diag(2.0 * counts)
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        strong = (counts > 5).astype(float)
        s = Q.sum()
        # fraction of link mass lying between strongly assigned nodes
        scores.append((Q * np.outer(strong, strong)).sum() / s if s > 0 else 0.0)
        Qs.append(Q[np.ix_(a, a)])
        Ts.append(Q[np.ix_(b, a)])
    scores = np.array(scores)
    tot = scores.sum()
    w = scores / tot if tot > 0 else np.full(maps, 1.0 / maps)
    S = np.zeros((n, n))
    T = np.zeros((m, n))
    for wi, Qi, Ti in zip(w, Qs, Ts):
        S += wi * Qi
        T += wi * Ti
    ww, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / ww)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)