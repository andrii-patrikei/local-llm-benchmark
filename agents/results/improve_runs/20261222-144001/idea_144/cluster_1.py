import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, keep = 20, 10
    Qs, As, Bs = [], [], []
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Qs.append(C / d[:, None] / d)
        As.append(a)
        Bs.append(b)
    tot = sum(Qs)
    scores = []
    for i in range(maps):
        Qbar = (tot - Qs[i]) / (maps - 1)
        x, yv = Qs[i].ravel(), Qbar.ravel()
        xc, yc = x - x.mean(), yv - yv.mean()
        den = np.sqrt((xc * xc).sum() * (yc * yc).sum())
        scores.append((xc * yc).sum() / den if den > 0 else 0.0)
    order = np.argsort(scores)[::-1][:keep]
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in order:
        S += Qs[i][np.ix_(As[i], As[i])] / keep
        T += Qs[i][np.ix_(Bs[i], As[i])] / keep
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)