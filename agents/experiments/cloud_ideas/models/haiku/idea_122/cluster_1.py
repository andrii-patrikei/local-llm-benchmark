import numpy as np
from movement_lab import train_map, dist, links, top_vectors, kmeans, unit_rows

GROUPS = 7


def vote_links_snn(Ztr, Zte, seed, maps=20, size=7, passes=200, k=10):
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    # shared-neighbour term: keep the k strongest entries of each row of S
    Kn = np.zeros_like(S)
    idx = np.argsort(-S, axis=1)[:, :k]
    rows = np.arange(len(S))[:, None]
    Kn[rows, idx] = 1.0
    SNN = Kn @ Kn.T / k
    S_new = S + 0.5 * SNN
    w, U, d = top_vectors(S_new, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    return lab, ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    return vote_links_snn(Ztr, Zte, seed)
