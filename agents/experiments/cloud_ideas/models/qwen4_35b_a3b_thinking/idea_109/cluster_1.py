import numpy as np
from movement_lab import train_map, dist, links, top_vectors, unit_rows, kmeans, GROUPS


def cluster(Ztr, Zte, seed):
    Ztr, Zte = np.clip(Ztr, -2, 2), np.clip(Zte, -2, 2)
    maps, size, passes = 20, 7, 200
    S = np.zeros((len(Ztr), len(Ztr)))
    T = np.zeros((len(Zte), len(Ztr)))
    for i in range(maps):
        W = train_map(Ztr, 1000 * seed + i, size, passes=passes)
        a, b = dist(Ztr, W).argmin(1), dist(Zte, W).argmin(1)
        C = links(Ztr, W) + np.diag(2.0 * np.bincount(a, minlength=len(W)))
        d = np.sqrt(np.maximum(C.sum(1), 1))
        Q = C / d[:, None] / d
        S += Q[np.ix_(a, a)] / maps
        T += Q[np.ix_(b, a)] / maps
    w, U, d = top_vectors(S, GROUPS)
    unit = unit_rows(U)
    lab7, _ = kmeans(unit, GROUPS, seed)

    # within coherence; least coherent NON-EMPTY group
    Cg = np.full(GROUPS, np.inf)
    for g in range(GROUPS):
        rows = np.where(lab7 == g)[0]
        if len(rows):
            Cg[g] = -S[np.ix_(rows, rows)].mean()
    s = int(np.argmin(Cg))

    clusters = [np.where(lab7 == g)[0] for g in range(GROUPS)]
    rows_s = clusters[s]
    split_pair = None
    if len(rows_s) >= 2:
        sub, _ = kmeans(unit[rows_s], 2, seed)
        c0, c1 = rows_s[sub == 0], rows_s[sub == 1]
        if len(c0) and len(c1):
            clusters[s] = c0
            clusters.append(c1)
            split_pair = (s, len(clusters) - 1)

    if split_pair is not None:
        nc = len(clusters)
        best_pair, best_val = None, -np.inf
        for i in range(nc):
            for j in range(i + 1, nc):
                if (i, j) == split_pair:
                    continue
                val = S[np.ix_(clusters[i], clusters[j])].mean()
                if val > best_val:
                    best_val, best_pair = val, (i, j)
        if best_pair is not None:
            i, j = best_pair
            clusters[i] = np.concatenate([clusters[i], clusters[j]])
            clusters.pop(j)

    centres = np.stack([unit[c].mean(0) for c in clusters])
    V = unit_rows(T / np.sqrt(np.maximum(T.sum(1), 1e-12))[:, None] / d @ U / w)
    gtr = np.zeros(len(Ztr), int)
    for gi, c in enumerate(clusters):
        gtr[c] = gi
    gte = ((V[:, None] - centres[None]) ** 2).sum(2).argmin(1)
    return gtr, gte