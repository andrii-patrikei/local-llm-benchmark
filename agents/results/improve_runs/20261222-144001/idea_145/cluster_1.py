import numpy as np
import movement_lab as ml


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(20):
        W = ml.train_map(Ztr, 1000 * seed + i, 7, passes=200)
        Dt, Ds = ml.dist(Ztr, W), ml.dist(Zte, W)
        tt = Dt.argsort(1)[:, :3]
        a, b, c = tt[:, 0], tt[:, 1], tt[:, 2]
        C = np.zeros((len(W), len(W)))
        np.add.at(C, (a, b), 1)
        C2 = np.zeros((len(W), len(W)))
        np.add.at(C2, (b, c), 1)
        C += 0.3 * C2
        C += C.T
        C[np.diag_indices_from(C)] += 2.0 * np.bincount(a, minlength=len(W))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 20
        T += Q[np.ix_(Ds.argmin(1), a)] / 20
    w, U, d = ml.top_vectors(S, ml.GROUPS)
    lab, centres = ml.kmeans(ml.unit_rows(U), ml.GROUPS, seed)
    V = ml.unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)