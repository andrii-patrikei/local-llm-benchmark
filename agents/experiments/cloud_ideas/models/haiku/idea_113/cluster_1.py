import numpy as np
import movement_lab as ml
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    GROUPS = 7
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
    X = unit_rows(U)
    lab, centres = kmeans(X, GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)

    # margin of each training row: own centre vs nearest other centre (squared distances)
    D2 = ((X[:, None] - centres[None]) ** 2).sum(2)
    own = D2[np.arange(len(X)), lab]
    other = np.where(np.arange(GROUPS)[None] == lab[:, None], np.inf, D2).min(1)
    m = own / np.maximum(other, 1e-12)
    keep = m <= np.median(m)

    new = centres.copy()
    for j in range(GROUPS):
        sel = keep & (lab == j)
        if sel.any():
            new[j] = X[sel].mean(0)

    lab_new = ((X[:, None] - new[None]) ** 2).sum(2).argmin(1)
    test_lab = ((V[:, None] - new[None]) ** 2).sum(2).argmin(1)
    return lab_new, test_lab
