import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(30):
        W = train_map(Ztr, 1000 * seed + i, 8, passes=100)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / 30
        T += Q[np.ix_(b, a)] / 30
    w, U, d = top_vectors(S, GROUPS)
    Us = U / np.maximum(U.std(0), 1e-12)          # column scaling
    lab1, _ = kmeans(Us, GROUPS, seed)
    n = np.bincount(lab1, minlength=GROUPS).astype(float)
    wgt = n.mean() / np.maximum(n, 1)             # inverse group-size imbalance
    Us = Us * wgt[lab1][:, None]
    lab, centres = kmeans(Us, GROUPS, seed)
    Tn = T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d
    V = Tn @ Us                                   # test rows in the rescaled space
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
