import numpy as np
from movement_lab import vote_links, dist


def cluster(Ztr, Zte, seed):
    """Merge near-duplicate training rows (closest 7-NN pairs below 0.8 * median nn
    distance, greedily one-to-one) into their average, run the 20-map vote on the
    reduced matrix, give merged rows the group of their average."""
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    n = len(Ztr)
    D = dist(Ztr, Ztr, manhattan=False)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, 1)[:, :7]
    med = np.median(D[np.arange(n), D.argmin(1)])
    cands = sorted((D[i, j], i, j) for i in range(n) for j in nn[i]
                   if j > i and D[i, j] < 0.8 * med)
    used = np.zeros(n, bool)
    merged = []
    for d, i, j in cands:
        if not used[i] and not used[j]:
            used[i] = used[j] = True
            merged.append((i, j))
    keep = [i for i in range(n) if not used[i]]
    if merged:
        m = np.array(merged)
        Zred = np.vstack([Ztr[keep], 0.5 * (Ztr[m[:, 0]] + Ztr[m[:, 1]])])
    else:
        Zred = Ztr[keep]
    origin = [[i] for i in keep] + [[i, j] for i, j in merged]
    lab_red, gte = vote_links(Zred, Zte, seed, maps=20, size=7, passes=200)
    gtr = np.empty(n, int)
    for r, rows in enumerate(origin):
        gtr[rows] = lab_red[r]
    return gtr, gte