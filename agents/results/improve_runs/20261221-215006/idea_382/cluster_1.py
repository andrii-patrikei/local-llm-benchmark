import numpy as np
from movement_lab import train_map, top_vectors, kmeans, unit_rows, GROUPS


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    n = Ztr.shape[1]
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        dtr = np.abs(Ztr[:, None, :] - W[None])
        scale = np.array([max(np.median(dtr[:, :, c][dtr[:, :, c] > 0]), 0.05) for c in range(n)])
        ntr = (dtr / scale).sum(2)
        nte = (np.abs(Zte[:, None, :] - W[None]) / scale).sum(2)
        two = np.argsort(ntr, axis=1)[:, :2]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (two[:, 0], two[:, 1]), 1)
        C += C.T
        a, b = ntr.argmin(1), nte.argmin(1)
        C = C + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, dd = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / dd @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)