import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    Uu = unit_rows(U)
    D = np.sqrt(((V[:, None, :] - Uu[None, :, :]) ** 2).sum(2))
    k = min(15, len(Ztr))
    idx = np.argsort(D, axis=1)[:, :k]
    wts = np.exp(-np.take_along_axis(D, idx, axis=1))
    out = np.empty(len(Zte), int)
    for r in range(len(Zte)):
        scores = np.zeros(GROUPS)
        np.add.at(scores, lab[idx[r]], wts[r])
        out[r] = int(scores.argmax())
    return lab, out
