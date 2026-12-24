import numpy as np
from movement_lab import train_map, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = train_map(Ztr, 1000 * seed + i, 7, passes=200)
        D = dist(Ztr, W)
        two = np.argsort(D, axis=1)[:, :2]
        a, b = two[:, 0], two[:, 1]
        Da, Db = D[np.arange(len(D)), a], D[np.arange(len(D)), b]
        margin = (Db - Da) / (Db + Da + 1e-9)
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (a, b), margin)
        np.add.at(C, (b, a), margin)
        C = C + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        bT = dist(Zte, W).argmin(1)
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(bT, a)] / 20
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)