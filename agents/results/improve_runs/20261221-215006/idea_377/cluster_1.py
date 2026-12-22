import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    n, K, MAPS, SIZE, PASSES = len(Ztr), 12, 30, 8, 100
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1.0))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    # sparsify S: each row keeps its K largest similarities, diagonal forced in
    keep = np.argsort(-S, axis=1)[:, :K]
    rows = np.arange(n)
    in_keep = (keep == rows[:, None]).any(1)
    keep[~in_keep, -1] = rows[~in_keep]
    Ss = np.zeros_like(S)
    Ss[rows[:, None], keep] = S[rows[:, None], keep]
    Ssym = 0.5 * (Ss + Ss.T)
    w, U, d = top_vectors(Ssym, 7)
    lab, centres = kmeans(unit_rows(U), 7, seed)
    # test rows: largest mean similarity to a training group
    gm = np.full((len(Zte), 7), -np.inf)
    for g in range(7):
        idx = lab == g
        if idx.any():
            gm[:, g] = T[:, idx].mean(1)
    return lab, gm.argmax(1)