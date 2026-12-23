import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans

MAPS, SIZE, PASSES, GROUPS, K_NN = 20, 7, 200, 7, 7


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    # same training steps as vote_links
    S, T = np.zeros((len(Ztr), len(Ztr))), np.zeros((len(Zte), len(Ztr)))
    for i in range(MAPS):
        W = train_map(Ztr, 1000 * seed + i, SIZE, passes=PASSES)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / MAPS
        T += Q[np.ix_(b, a)] / MAPS
    w, U, d = top_vectors(S, GROUPS)
    lab, centres = kmeans(unit_rows(U), GROUPS, seed)
    Vtr = unit_rows(U)
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    # placing: vote of the K_NN nearest training rows in the embedding
    D = ((V[:, None, :] - Vtr[None]) ** 2).sum(2)
    nn = np.argsort(D, axis=1, kind="stable")[:, :K_NN]
    test = np.empty(len(Zte), dtype=int)
    for i in range(len(Zte)):
        labs = lab[nn[i]]                      # ordered nearest first
        counts = np.bincount(labs, minlength=GROUPS)
        top = counts.max()
        test[i] = next(l for l in labs if counts[l] == top)   # ties go to the nearest
    return lab, test
