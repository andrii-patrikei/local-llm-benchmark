import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed, maps=30, size=8, passes=100, k=35):
    Ztr, Zte = np.clip(Ztr, -3, 3), np.clip(Zte, -3, 3)
    # averaged co-association over the ensemble of short robust maps (as vote_links builds it)
    S = np.zeros((len(Ztr), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
    # top-k sparsify, symmetrize by elementwise max, row-normalize
    idx = np.argsort(-S, axis=1)[:, :k]
    Sp = np.zeros_like(S)
    np.put_along_axis(Sp, idx, np.take_along_axis(S, idx, 1), 1)
    Sp = np.maximum(Sp, Sp.T)
    Sp /= np.maximum(Sp.sum(1, keepdims=True), 1e-12)
    # spectral 7-group reading of the sparsified graph
    w, U, d = top_vectors(Sp, GROUPS)
    lab, _ = kmeans(unit_rows(U), GROUPS, seed)
    # test rows: group of the nearest training row in the clipped feature space
    gte = lab[dist(Zte, Ztr).argmin(1)]
    return lab, gte
