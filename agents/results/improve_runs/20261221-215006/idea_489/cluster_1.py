import numpy as np
import movement_lab as ml


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    maps, size, passes = 30, 8, 100
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = ml.train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = ml.dist(Ztr, W).argmin(1), ml.dist(Zte, W).argmin(1)
        C = ml.links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    R = S / np.maximum(S.sum(1, keepdims=True), 1e-12)
    lab0 = ml.kmeans(ml.unit_rows(ml.top_vectors(S, 7)[1]), 7, seed)[0]
    idx = np.argsort(-R, axis=1)[:, 1:8]
    flag = (lab0[idx] == lab0[:, None]).mean(1) < 0.5
    Sc = S.copy()
    Sc[flag, :] = 0.0
    Sc[:, flag] = 0.0
    w, U, d = ml.top_vectors(Sc, 7)
    lab, centres = ml.kmeans(ml.unit_rows(U), 7, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)