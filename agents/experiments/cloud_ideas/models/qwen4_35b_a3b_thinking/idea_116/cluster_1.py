import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans


def cluster(Ztr, Zte, seed):
    """Clipped 20-map vote_links, then two conservative neighbour relabellings."""
    Ztr = np.clip(Ztr, -2, 2)
    Zte = np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    n = len(Ztr)

    # S and T exactly as in the clipped vote_links method
    S = np.zeros((n, n))
    T = np.zeros((len(Zte), n))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a = dist(Ztr, W).argmin(1)
        b = dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps

    w, U, d = top_vectors(S, 7)
    Uu = unit_rows(U)
    lab, centres = kmeans(Uu, 7, seed)

    # canonical row order so ties do not depend on the shuffled input order
    order = np.lexsort(tuple(Ztr.T))
    rank = np.empty(n, int)
    rank[order] = np.arange(n)
    neigh = np.empty((n, 12), int)
    for i in range(n):
        neigh[i] = np.lexsort((rank, -S[i]))[:12]

    # two synchronous passes; +2 for the current label, ties go to the current label
    labels = lab.copy()
    rows = np.arange(n)
    for _ in range(2):
        counts = np.zeros((n, 7))
        np.add.at(counts, (np.repeat(rows, 12), labels[neigh.ravel()]), 1)
        counts[rows, labels] += 2.0
        mx = counts.max(1)
        new = np.empty(n, int)
        for i in range(n):
            c = counts[i]
            new[i] = labels[i] if c[labels[i]] == mx[i] else np.flatnonzero(c == mx[i]).min()
        labels = new

    # centres from the relabeled groups; an emptied centre stays unused
    new_centres = centres.copy()
    avail = np.ones(7, bool)
    for j in range(7):
        idx = np.where(labels == j)[0]
        if len(idx):
            new_centres[j] = Uu[idx].mean(0)
        else:
            avail[j] = False

    V = unit_rows((T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d) @ U / w)
    dists = ((V[:, None] - new_centres[None]) ** 2).sum(2)
    if not avail.all():
        dists[:, ~avail] = np.inf
    return labels, dists.argmin(1)