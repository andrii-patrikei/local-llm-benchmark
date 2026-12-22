import numpy as np
from movement_lab import train_map, links, dist, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes, NN = 20, 7, 200, 49
    n, m = len(Ztr), len(Zte)
    Srow = np.zeros((n, n))
    Trow = np.zeros((m, n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=NN))
        d = np.sqrt(np.maximum(C.sum(1), 1e-12))
        w, U, _ = top_vectors(C / d[:, None] / d, GROUPS)
        lab_nodes, _ = kmeans(unit_rows(U), GROUPS, seed + i)
        Srow += (lab_nodes[a][:, None] == lab_nodes[a][None]) / maps
        Trow += (lab_nodes[b][:, None] == lab_nodes[a][None]) / maps
    w2, U2, d2 = top_vectors(Srow, GROUPS)
    lab2, centres2 = kmeans(unit_rows(U2), GROUPS, seed)
    V = unit_rows(Trow / np.maximum(Trow.sum(1), 1e-12)[:, None] / d2 @ U2 / w2)
    return lab2, ((V[:, None] - centres2[None]) ** 2).sum(2).argmin(1)