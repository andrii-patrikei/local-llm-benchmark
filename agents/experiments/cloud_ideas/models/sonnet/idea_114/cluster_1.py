import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows


def cluster(Ztr, Zte, seed, maps=20, size=7, passes=200):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W), dist(Zte, W)
        tau = max(0.15 * a.min(1).mean(), 1e-9)
        P = np.exp(-(a - a.min(1, keepdims=True)) / tau)
        P /= P.sum(1, keepdims=True)
        Pt = np.exp(-(b - b.min(1, keepdims=True)) / tau)
        Pt /= Pt.sum(1, keepdims=True)
        C = links(Ztr, W) + np.diag(2.0 * P.sum(0))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        PQ = Q @ P.T
        S += P @ PQ / maps
        T += Pt @ PQ / maps
    S = (S + S.T) / 2
    w, U, d = top_vectors(S, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


if __name__ == "__main__":
    import time, movement_lab as ml
    t = time.time()
    print(ml.score(cluster, sets=("rqa",), seeds=(1,)), time.time() - t)
    X = ml.load("rqa")[0]
    Z = np.clip(ml.standardize(X, X)[0], -2, 2)
    a = dist(Z, train_map(Z, 0, 7, passes=200))
    P = np.exp(-(a - a.min(1, keepdims=True)) / (0.15 * a.min(1).mean()))
    P /= P.sum(1, keepdims=True)
    print("mean largest membership %.2f, effective nodes %.1f" % (P.max(1).mean(), (1 / (P ** 2).sum(1)).mean()))
    print("groups", len(set(cluster(Z, Z[:5], 1)[0])))
