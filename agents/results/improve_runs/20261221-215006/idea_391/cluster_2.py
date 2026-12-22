import numpy as np
from movement_lab import train_map, links, dist, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    Ws = [train_map(Ztr, 1000 * seed + i, size, passes=passes) for i in range(maps)]
    # co-association maps weighted by 1/(1 + mean nearest-prototype distance of training rows)
    wtr = np.array([1.0 / (1.0 + dist(Ztr, W).min(1).mean()) for W in Ws])
    wtr /= wtr.sum()
    S = np.zeros((len(Ztr), len(Ztr)))
    for i, W in enumerate(Ws):
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += wtr[i] * Q[np.ix_(a, a)]
    eig, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    # test rows: per-test-row map weights, so each test row is placed independently
    T = np.zeros((len(Zte), len(Ztr)))
    for i, W in enumerate(Ws):
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        dd = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / dd[:, None] / dd
        wb = 1.0 / (1.0 + dist(Zte, W).min(1))
        T += wb[:, None] * Q[np.ix_(b, a)]
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / eig)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)